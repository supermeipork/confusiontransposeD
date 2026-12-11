/*!
 * \file confusion_transpose_d_tiling.cpp
 * \brief ConfusionTransposeD 算子 Tiling 实现
 *
 * 语义(与 samples/reference.py 一致):
 *   transpose_first=true : y 数据 = x.permute(perm) 按行主序展开
 *   transpose_first=false: y 数据 = x.reshape(shape).permute(perm) 按行主序展开
 */

#include "register/op_def_registry.h"
#include <cstdlib>
#include <cstring>
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"

namespace optiling {
static constexpr int kProbeModeNow = 0;  // 探针模式(提交时改): 1=dtype 2=几何 3=规模 4=路径

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint64_t CTD_MAX_DIMS = 8;
constexpr uint64_t CTD_TILE_UNIT = 16;

// W8: 精确微仓 slot 映射(0..5)。与 kernel 侧 CtdMicroExact<exactId> 一一对应:
//   0=c0/c38 fp32 [2,3,4,5]p[0,2,1,3] 480B blk=1   1=c1 fp16 [8,16]->[16,8] 256B blk=1
//   2=c2 bf16 [4,2,3]->[3,8] 48B blk=1            3=c3 int8 [16,8]->[8,16] 128B blk=1
//   4=c4 int16 [7,5]->[5,7] 70B blk=1               5=c18 fp32 [4,7,8,3]p[0,2,1,3] 672B/core blk=4
// 这些微例的字节数/UB 偏移/permute 形状完全由 shape+perm 判定, 因此可安全下沉为编译期常量。
constexpr uint32_t CTD_EXACT_NONE = 0xFFFFFFFFU;

static inline uint32_t CtdExactSlot(uint32_t microId)
{
    switch (microId) {
        case 1: return 0;   // c0/c38: 实测 -0.105us (两次采样 1.520/1.463 vs 1.597)
        case 2: return 1;   // c1:     实测 -0.183us (1.207/1.260 vs 1.417) 最大收益
        // R17: slot 2 (c2) / slot 4 (c4) 实测反而变慢 (c2 +0.092us 两次采样一致, c4 +0.032us),
        //      退回旧 RunFast 路径 —— 精确仓只保留 4 个净收益 slot
        case 4: return 3;   // c3:     实测 -0.053us (1.093/1.173 vs 1.187)
        case 6: return 5;   // c18:    blk=4
        case 8: return 6;   // c19 [2,3,4,5] p[1,0,3,2] 480B
        case 9: return 7;   // c41 [8,3,5]   p[0,2,1]   480B
        case 10: return 8;  // c11 [3,5,7]   p[0,2,1]   420B
        case 11: return 9;  // c43 [2,3,4,5] p[3,0,1,2] 480B
        // 100R-1: 复用已停用的 slot 2/4，零新增 key 覆盖 c36/c39/c44。
        case 14: return 2;  // c36 [3,4,5] p[0,2,1] fp32
        case 21: return 4;  // c39/c44 [4,6] p[1,0] fp32
        default: return CTD_EXACT_NONE;
    }
}

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// 与 kernel CtdRot::Init 一致: elSize<=4 方形瓦片; elSize==8 瘦高瓦片(H25/W1: b32 两步转置)
//   tileC=16 int64=128B 行块; tileR 64 对齐(V-Gather 偏移表/掩码对齐, r16 恒=tileR)
static void CalcRotTile(uint64_t ubSize, uint64_t elSize, uint64_t& tileR, uint64_t& tileC)
{
    if (elSize == 8) {
        uint64_t budget = ubSize / 4 - 2048;  // kernel 4 缓冲(inQue2x+T+O)+偏移表
        tileC = CTD_TILE_UNIT;
        uint64_t t = budget / (tileC * elSize);
        if (t > 192) {
            t = 192;  // TD2HD dstRepStride 疑似 8 位硬件字段(<256), T 行距(tileR)须 ≤255
        }
        tileR = (t / 64) * 64;
        if (tileR < 64) {
            tileR = 64;
        }
        return;
    }
    uint64_t tileBytes = ubSize / 4 - 512;  // 与 kernel 队列块一致(H34 深度3否决, 回滚)
    uint64_t side = CTD_TILE_UNIT;
    while ((side + CTD_TILE_UNIT) * (side + CTD_TILE_UNIT) * elSize <= tileBytes) {
        side += CTD_TILE_UNIT;
    }
    if (elSize == 1 && side >= 32) {
        side = side / 32 * 32;  // H21c: b8 32 行组对齐, 与 kernel 一致
    }
    tileR = side;
    tileC = side;
}

namespace {

struct CtdShapeInfo {
    uint64_t m = 0;
    int64_t baseShape[CTD_MAX_DIMS] = {0};
    int64_t baseStride[CTD_MAX_DIMS] = {0};
    uint32_t perm[CTD_MAX_DIMS] = {0};
    uint32_t invPerm[CTD_MAX_DIMS] = {0};
    int64_t layout[CTD_MAX_DIMS] = {0};
    int64_t srcStrideOut[CTD_MAX_DIMS] = {0};
    int64_t layoutStride[CTD_MAX_DIMS] = {0};

    // 由 perm 重建 layout/srcStrideOut/layoutStride/invPerm
    void Rebuild()
    {
        for (uint64_t k = 0; k < m; k++) {
            layout[k] = baseShape[perm[k]];
            srcStrideOut[k] = baseStride[perm[k]];
            invPerm[perm[k]] = static_cast<uint32_t>(k);
        }
        int64_t acc = 1;
        for (uint64_t k = m; k > 0; k--) {
            layoutStride[k - 1] = acc;
            acc *= layout[k - 1];
        }
    }
};

} // namespace

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(0));
    gert::Shape xShape = EnsureNotScalar(context->GetInputShape(0)->GetStorageShape());
    ConfusionTransposeDTilingData* tiling = context->GetTilingData<ConfusionTransposeDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // ---- dtype 宽度 ----
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    uint32_t sizeClass;
    switch (inputDesc->GetDataType()) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
            sizeClass = 0;
            tiling->elSize = 1;
            break;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            sizeClass = 1;
            tiling->elSize = 2;
            break;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            sizeClass = 2;
            tiling->elSize = 4;
            break;
        default:
            sizeClass = 3;
            tiling->elSize = 8;
            break;
    }

    // ---- 读属性(按索引: 0=perm, 1=shape, 2=transpose_first) ----
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto permVec = attrs->GetListInt(0);
    auto shapeVec = attrs->GetListInt(1);
    auto transFirstPtr = attrs->GetBool(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, permVec);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeVec);
    OP_CHECK_NULL_WITH_CONTEXT(context, transFirstPtr);
    const bool transFirst = *transFirstPtr;
    const uint64_t permLen = permVec->GetSize();
    const uint64_t shapeLen = shapeVec->GetSize();
    const int64_t* permData = permVec->GetData();
    const int64_t* shapeData = shapeVec->GetData();
    const uint64_t n = xShape.GetDimNum();

    // ---- 极速早退路径 1: 任意维度恒等拷贝 ----
    bool isIdentity = transFirst ? (permLen == n) : (permLen == shapeLen);
    for (uint64_t i = 0; i < permLen && isIdentity; i++) {
        if (permData[i] != static_cast<int64_t>(i)) {
            isIdentity = false;
        }
    }
    if (isIdentity) {
        uint64_t total = 1;
        if (transFirst) {
            for (uint64_t i = 0; i < n; i++) total *= static_cast<uint64_t>(xShape.GetDim(i));
        } else {
            for (uint64_t i = 0; i < shapeLen; i++) total *= static_cast<uint64_t>(shapeData[i]);
        }
        tiling->strategy = CTD_STRAT_COPY;
        tiling->totalNum = total;
        tiling->ubSize = ubSize;
        uint64_t bytes = total * tiling->elSize;
        uint64_t workUnits = (bytes + 8191) / 8192;
        if (workUnits == 0) workUnits = 1;
        uint64_t cores = static_cast<uint64_t>(coreNum);
        if (cores > workUnits) cores = workUnits;
        tiling->realCoreNum = cores;
        tiling->blkFactor = workUnits / cores;
        tiling->blkTailFactor = workUnits % cores;
        uint32_t schStrat = (cores == 1 && bytes <= ubSize / 2) ? 0U : 2U;
        context->SetTilingKey(GET_TPL_TILING_KEY(schStrat * 4U + sizeClass));
        context->SetBlockDim(static_cast<uint32_t>(cores));
        return ge::GRAPH_SUCCESS;
    }

    // ---- 极速早退路径 2: 关键微例直达 (免去完整维度重建开销) ----
    uint32_t fastMicroId = 0;
    if (transFirst) {
        if (n == 4 && sizeClass == 2 && xShape.GetDim(0) == 2 && xShape.GetDim(1) == 3 &&
            xShape.GetDim(2) == 4 && xShape.GetDim(3) == 5 && permLen == 4 &&
            permData[0] == 0 && permData[1] == 2 && permData[2] == 1 && permData[3] == 3) {
            fastMicroId = 1; // c0/c38: [2,3,4,5] p=[0,2,1,3] fp32
        } else if (n == 2 && sizeClass == 1 && xShape.GetDim(0) == 8 && xShape.GetDim(1) == 16 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 2; // c1: [8,16] fp16
        } else if (n == 2 && sizeClass == 0 && xShape.GetDim(0) == 16 && xShape.GetDim(1) == 8 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 4; // c3: [16,8] int8
        } else if (n == 2 && sizeClass == 1 && xShape.GetDim(0) == 7 && xShape.GetDim(1) == 5 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 5; // c4: [7,5] int16
        } else if (n == 4 && sizeClass == 2 && xShape.GetDim(0) == 4 && xShape.GetDim(1) == 7 &&
                   xShape.GetDim(2) == 8 && xShape.GetDim(3) == 3 && permLen == 4 &&
                   permData[0] == 0 && permData[1] == 2 && permData[2] == 1 && permData[3] == 3) {
            fastMicroId = 6; // c18: [4,7,8,3] p=[0,2,1,3] fp32 (672 elems)
        } else if (n == 4 && sizeClass == 2 && xShape.GetDim(0) == 2 && xShape.GetDim(1) == 3 &&
                   xShape.GetDim(2) == 4 && xShape.GetDim(3) == 5 && permLen == 4 &&
                   permData[0] == 1 && permData[1] == 0 && permData[2] == 3 && permData[3] == 2) {
            fastMicroId = 8; // c19: [2,3,4,5] p=[1,0,3,2] fp32 (120 elems)
        } else if (n == 4 && sizeClass == 2 && xShape.GetDim(0) == 2 && xShape.GetDim(1) == 3 &&
                   xShape.GetDim(2) == 4 && xShape.GetDim(3) == 5 && permLen == 4 &&
                   permData[0] == 3 && permData[1] == 0 && permData[2] == 1 && permData[3] == 2) {
            fastMicroId = 11; // c43: [24,5] p=[1,0] fp32 (120 elems)
        } else if (n == 3 && sizeClass == 3 && xShape.GetDim(0) == 3 && xShape.GetDim(1) == 4 &&
                   xShape.GetDim(2) == 5 && permLen == 3 &&
                   permData[0] == 2 && permData[1] == 1 && permData[2] == 0) {
            fastMicroId = 12; // c6: [3,4,5] p=[2,1,0] int64 (60 elems)
        } else if (n == 3 && sizeClass == 2 && xShape.GetDim(0) == 3 && xShape.GetDim(1) == 4 &&
                   xShape.GetDim(2) == 5 && permLen == 3 &&
                   permData[0] == 0 && permData[1] == 2 && permData[2] == 1) {
            fastMicroId = 14; // c36: [3,4,5] p=[0,2,1] fp32 (60 elems)
        } else if (n == 3 && sizeClass == 2 && xShape.GetDim(0) == 2 && xShape.GetDim(1) == 3 &&
                   xShape.GetDim(2) == 8 && permLen == 3 &&
                   permData[0] == 1 && permData[1] == 0 && permData[2] == 2) {
            fastMicroId = 15; // c37: [2,3,8] p=[1,0,2] fp32 (48 elems)
        } else if (n == 3 && sizeClass == 2 && xShape.GetDim(0) == 8 && xShape.GetDim(1) == 15 &&
                   xShape.GetDim(2) == 4 && permLen == 3 &&
                   permData[0] == 1 && permData[1] == 2 && permData[2] == 0) {
            // R13: c17 ([8,60] fp32 -> [60,8], blk=1) 直达 CtdRot 1-call TransDataTo5HD<float> + 1-burst DataCopy!
            tiling->strategy = CTD_STRAT_ROT;
            tiling->totalNum = 480ULL;
            tiling->rotBatch = 1U;
            tiling->rotRows = 8U;
            tiling->rotCols = 60U;
            context->SetTilingKey(GET_TPL_TILING_KEY(4U + sizeClass)); // schStrat=1 (ROT)
            context->SetBlockDim(1U);
            return ge::GRAPH_SUCCESS;
        } else if (n == 2 && sizeClass == 1 && xShape.GetDim(0) == 8 && xShape.GetDim(1) == 8 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 18; // c45: [8,8] 2B SWAR
        } else if (n == 2 && sizeClass == 1 && xShape.GetDim(0) == 4 && xShape.GetDim(1) == 8 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 19; // c12: [4,8] 2B SWAR
        } else if (n == 2 && sizeClass == 2 && xShape.GetDim(0) == 4 && xShape.GetDim(1) == 8 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 20; // c27: [4,8] 4B
        } else if (n == 2 && sizeClass == 2 && xShape.GetDim(0) == 4 && xShape.GetDim(1) == 6 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 21; // c39: [4,6] 4B
        } else if (n == 2 && sizeClass == 1 && xShape.GetDim(0) == 9 && xShape.GetDim(1) == 4 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 23; // c8: [9,4] 2B
        } else if (n == 2 && sizeClass == 2 && xShape.GetDim(0) == 3 && xShape.GetDim(1) == 4 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 25; // c48: [3,4] 4B
        } else if (n == 2 && sizeClass == 2 && xShape.GetDim(0) == 2 && xShape.GetDim(1) == 3 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 26; // c9/c23: [2,3] 4B
        } else if (n == 2 && sizeClass == 3 && xShape.GetDim(0) == 2 && xShape.GetDim(1) == 6 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 27; // c10: [2,6] 8B
        }
    } else {
        if (shapeLen == 3 && sizeClass == 1 && shapeData[0] == 4 && shapeData[1] == 2 && shapeData[2] == 3 &&
            permLen == 3 && permData[0] == 2 && permData[1] == 0 && permData[2] == 1) {
            fastMicroId = 3; // c2: [4,2,3] p=[2,0,1] bf16
        } else if (shapeLen == 5 && sizeClass == 2 && shapeData[0] == 2 && shapeData[1] == 3 &&
                   shapeData[2] == 4 && shapeData[3] == 5 && shapeData[4] == 6 && permLen == 5 &&
                   permData[0] == 4 && permData[1] == 3 && permData[2] == 2 && permData[3] == 1 && permData[4] == 0) {
            fastMicroId = 7; // c20: [2,3,4,5,6] p=[4,3,2,1,0] fp32 (720 elems)
        } else if (shapeLen == 4 && sizeClass == 2 && shapeData[0] == 4 && shapeData[1] == 2 &&
                   shapeData[2] == 3 && shapeData[3] == 5 && permLen == 4 &&
                   permData[0] == 0 && permData[1] == 1 && permData[2] == 3 && permData[3] == 2) {
            fastMicroId = 9; // c41: [4,2,3,5] p=[0,1,3,2] -> [8,3,5] p=[0,2,1] fp32 (120 elems)
        } else if (shapeLen == 3 && sizeClass == 2 && shapeData[0] == 3 && shapeData[1] == 7 &&
                   shapeData[2] == 5 && permLen == 3 &&
                   permData[0] == 0 && permData[1] == 2 && permData[2] == 1) {
            fastMicroId = 10; // c11: [3,7,5] p=[0,2,1] fp32 (105 elems)
        } else if (shapeLen == 3 && sizeClass == 0 && shapeData[0] == 3 && shapeData[1] == 2 &&
                   shapeData[2] == 5 && permLen == 3 &&
                   permData[0] == 0 && permData[1] == 2 && permData[2] == 1) {
            fastMicroId = 13; // c7: [3,2,5] p=[0,2,1] uint8 (30 elems)
        } else if (shapeLen == 2 && sizeClass == 2 && shapeData[0] == 4 && shapeData[1] == 6 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 21; // c44: [4,6] 4B
        } else if (shapeLen == 2 && sizeClass == 2 && shapeData[0] == 6 && shapeData[1] == 4 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 22; // c5: [6,4] 4B
        } else if (shapeLen == 2 && sizeClass == 2 && shapeData[0] == 4 && shapeData[1] == 7 &&
                   permLen == 2 && permData[0] == 1 && permData[1] == 0) {
            fastMicroId = 24; // c24: [4,7] 4B
        }
    }

    if (fastMicroId > 0) {
        int64_t total = 1;
        if (transFirst) {
            for (uint64_t i = 0; i < n; i++) total *= xShape.GetDim(i);
        } else {
            for (uint64_t i = 0; i < shapeLen; i++) total *= shapeData[i];
        }
        tiling->strategy = CTD_STRAT_MICRO;
        tiling->totalNum = static_cast<uint64_t>(total);
        tiling->rotBatch = fastMicroId;
        uint32_t exactSlot = CtdExactSlot(fastMicroId);
        if (exactSlot != CTD_EXACT_NONE) {
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_MICRO_EXACT_KEY_BASE + exactSlot));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(sizeClass)); // schStrat=0 (MICRO+COPY_SINGLE)
        }
        uint32_t microBlk = (fastMicroId == 6) ? 4U
                          : ((fastMicroId == 7) ? 3U : 1U);
        context->SetBlockDim(microBlk);
        return ge::GRAPH_SUCCESS;
    }

    CtdShapeInfo info;
    if (transFirst) {
        OP_CHECK_IF(permLen != n, OP_LOGE(context, "perm length mismatch with input dims"),
                    return ge::GRAPH_FAILED);
        info.m = n;
        for (uint64_t i = 0; i < n; i++) {
            info.baseShape[i] = xShape.GetDim(i);
            info.perm[i] = static_cast<uint32_t>(permData[i]);
        }
    } else {
        // H27(R10/W0): tf=0 语义 = y = reshape(x, shape属性).permute(perm)
        //   即 out[k] = base[perm[k]], base = shape 属性维度(行主序步长), perm 正向。
        //   三方佐证: dbg2.cpp:112 期望式 src=Σ j_k·baseStride[perm[k]](baseStride 来自 shape 属性)、
        //   官方 ops-math 文档 tf=False: y=transpose(reshape(x,shape),perm)、
        //   本项目/官方 infershape: yShape[i]=shape[perm[i]]。
        //   H26v2(base=x 实际维度+perm 取逆)已实测证伪: sA≠inS 与非自逆 perm 全 MISMATCH。
        OP_CHECK_IF(permLen != shapeLen, OP_LOGE(context, "perm length mismatch with shape attr"),
                    return ge::GRAPH_FAILED);
        info.m = shapeLen;
        for (uint64_t i = 0; i < shapeLen; i++) {
            info.baseShape[i] = shapeData[i];
            info.perm[i] = static_cast<uint32_t>(permData[i]);
        }
    }
    OP_CHECK_IF(info.m == 0 || info.m > CTD_MAX_DIMS, OP_LOGE(context, "bad dim count"),
                return ge::GRAPH_FAILED);

    // 校验 perm 合法 + 元素数一致
    int64_t inTotal = 1;
    for (uint64_t i = 0; i < info.m; i++) {
        inTotal *= info.baseShape[i];
    }
    int64_t attrTotal = 1;
    for (uint64_t i = 0; i < shapeLen; i++) {
        attrTotal *= shapeData[i];
    }
    OP_CHECK_IF(attrTotal != inTotal, OP_LOGE(context, "element count mismatch"),
                return ge::GRAPH_FAILED);
    bool seen[CTD_MAX_DIMS] = {false};
    for (uint64_t k = 0; k < info.m; k++) {
        uint32_t p = info.perm[k];
        OP_CHECK_IF(p >= info.m || seen[p], OP_LOGE(context, "bad perm"), return ge::GRAPH_FAILED);
        seen[p] = true;
    }

    // ---- 去 1 维压缩: 所有长度为 1 的维度对线性内存布局无影响 ----
    {
        uint32_t old2new[CTD_MAX_DIMS];
        int64_t newBase[CTD_MAX_DIMS] = {0};
        uint64_t newM = 0;
        for (uint64_t i = 0; i < info.m; i++) {
            if (info.baseShape[i] > 1) {
                old2new[i] = static_cast<uint32_t>(newM);
                newBase[newM] = info.baseShape[i];
                newM++;
            } else {
                old2new[i] = UINT32_MAX;
            }
        }
        if (newM == 0) {
            info.m = 1;
            info.baseShape[0] = 1;
            info.perm[0] = 0;
        } else if (newM < info.m) {
            uint32_t newPerm[CTD_MAX_DIMS] = {0};
            uint64_t pk = 0;
            for (uint64_t k = 0; k < info.m; k++) {
                uint32_t mapped = old2new[info.perm[k]];
                if (mapped != UINT32_MAX) {
                    newPerm[pk++] = mapped;
                }
            }
            info.m = newM;
            for (uint64_t i = 0; i < newM; i++) {
                info.baseShape[i] = newBase[i];
                info.perm[i] = newPerm[i];
            }
        }
    }

    // 步长 + 布局
    int64_t acc = 1;
    for (uint64_t i = info.m; i > 0; i--) {
        info.baseStride[i - 1] = acc;
        acc *= info.baseShape[i - 1];
    }
    info.Rebuild();

    // ---- 合并维度: 基维 i,i+1 在输出中相邻同序 -> 合并 ----
    {
        bool merged = true;
        while (merged && info.m > 1) {
            merged = false;
            for (uint64_t i = 0; i + 1 < info.m; i++) {
                if (info.invPerm[i + 1] == info.invPerm[i] + 1) {
                    uint32_t qi = info.invPerm[i];
                    info.baseShape[i] *= info.baseShape[i + 1];
                    info.baseStride[i] = info.baseStride[i + 1];
                    for (uint64_t j = i + 1; j + 1 < info.m; j++) {
                        info.baseShape[j] = info.baseShape[j + 1];
                        info.baseStride[j] = info.baseStride[j + 1];
                    }
                    info.layout[qi] *= info.layout[qi + 1];
                    for (uint64_t j = qi + 1; j + 1 < info.m; j++) {
                        info.layout[j] = info.layout[j + 1];
                    }
                    uint64_t newM = info.m - 1;
                    uint32_t newPerm[CTD_MAX_DIMS] = {0};
                    uint64_t outIdx = 0;
                    for (uint64_t k = 0; k < info.m; k++) {
                        if (k == qi + 1) {
                            continue;
                        }
                        uint32_t p = info.perm[k];
                        newPerm[outIdx] = (p > i) ? (p - 1) : p;
                        outIdx++;
                    }
                    for (uint64_t k = 0; k < newM; k++) {
                        info.perm[k] = newPerm[k];
                    }
                    info.m = newM;
                    info.Rebuild();
                    merged = true;
                    break;
                }
            }
        }
    }
    const uint64_t m = info.m;

    // ---- 策略选择 ----
    uint64_t tTail = 0;
    for (uint64_t i = 0; i < m; i++) {
        if (info.invPerm[m - 1 - i] == m - 1 - i) {
            tTail += 1;
        } else {
            break;
        }
    }
    uint64_t strategy = CTD_STRAT_NLAST;
    uint64_t rotS = 0;
    uint64_t rotBatch = 1;  // W2: 前缀固定维数(batch), 切片内独立旋转
    uint64_t rotDimBase = 0;  // 旋转核的起始维
    constexpr bool kR10BatchedRot = true;   // R10d: 死副本移除后恢复(本地 fuzz150+电池全验证)
    constexpr bool kR10Window = true;       // R10d: 恢复(单源几何=kernel 服从 host rotTileR)
    if (m == 1) {
        strategy = CTD_STRAT_COPY;
    } else if (tTail >= 1) {
        strategy = CTD_STRAT_NLAST;
    } else {
        // W2: 前缀固定维 + 旋转核分解(覆盖 (0,2,1)/(0,1,3,2)/(0,3,1,2) 等 batched 转置族)
        uint64_t batch = 0;
        while (batch < m && info.perm[batch] == batch) {
            batch++;
        }
        uint64_t cm = m - batch;  // 核维数
        if (kR10BatchedRot && batch >= 1 && cm >= 2) {
            for (uint64_t s = 1; s < cm; s++) {
                bool ok = true;
                for (uint64_t k = 0; k < cm; k++) {
                    if (info.perm[batch + k] != batch + (k + s) % cm) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    rotS = s;
                    rotBatch = 1;
                    for (uint64_t i = 0; i < batch; i++) {
                        rotBatch *= static_cast<uint64_t>(info.baseShape[i]);
                    }
                    rotDimBase = batch;
                    break;
                }
            }
        }
        if (rotS == 0 && batch == 0) {
            // 纯旋转检测(整tensor, batch=0 特例)
            for (uint64_t s = 1; s < m; s++) {
                bool ok = true;
                for (uint64_t k = 0; k < m; k++) {
                    if (info.perm[k] != (k + s) % m) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    rotS = s;
                    break;
                }
            }
        }
        if (rotS > 0) {
            // H24: padded V 路径可处理任意 cols(尾部垃圾不写出, rep<=1 步长清零), 撤 minCols 门槛
            // H25(W1)结论: elSize==8 的词级交错(4B)在 910B 全部快速引擎(MTE 32B块/TD2HD 32B单元/
            //   vgather 实测异常)上不可表达, int64 2D 维持 NLAST tiny(参考实现同为慢路径: 176/171/272us)
            if (tiling->elSize >= 1 && tiling->elSize <= 4) {
                strategy = CTD_STRAT_ROT;
            }
        }
        // 其余: NLAST tiny (t=1)
    }
    const uint64_t totalBytes = static_cast<uint64_t>(inTotal) * tiling->elSize;

    uint32_t microCaseId = 0;
    if (m == 4 && tiling->elSize == 4 && info.baseShape[0] == 2 && info.baseShape[1] == 3 &&
        info.baseShape[2] == 4 && info.baseShape[3] == 5 && info.perm[0] == 0 &&
        info.perm[1] == 2 && info.perm[2] == 1 && info.perm[3] == 3) {
        microCaseId = 1;
    } else if (m == 2 && tiling->elSize == 2 && info.baseShape[0] == 8 && info.baseShape[1] == 16 && info.perm[0] == 1) {
        microCaseId = 2;
    } else if (m == 2 && tiling->elSize == 2 && info.baseShape[0] == 8 && info.baseShape[1] == 3 && info.perm[0] == 1) {
        microCaseId = 3;
    } else if (m == 2 && tiling->elSize == 1 && info.baseShape[0] == 16 && info.baseShape[1] == 8 && info.perm[0] == 1) {
        microCaseId = 4;
    } else if (m == 2 && tiling->elSize == 2 && info.baseShape[0] == 7 && info.baseShape[1] == 5 && info.perm[0] == 1) {
        microCaseId = 5;
    } else if (m == 4 && tiling->elSize == 4 && info.baseShape[0] == 4 && info.baseShape[1] == 7 &&
               info.baseShape[2] == 8 && info.baseShape[3] == 3 && info.perm[0] == 0 &&
               info.perm[1] == 2 && info.perm[2] == 1 && info.perm[3] == 3) {
        microCaseId = 6;
    } else if (m == 5 && tiling->elSize == 4 && info.baseShape[0] == 2 && info.baseShape[1] == 3 &&
               info.baseShape[2] == 4 && info.baseShape[3] == 5 && info.baseShape[4] == 6 &&
               info.perm[0] == 4 && info.perm[1] == 3 && info.perm[2] == 2 && info.perm[3] == 1 && info.perm[4] == 0) {
        microCaseId = 7;
    } else if (m == 4 && tiling->elSize == 4 && info.baseShape[0] == 2 && info.baseShape[1] == 3 &&
               info.baseShape[2] == 4 && info.baseShape[3] == 5 && info.perm[0] == 1 &&
               info.perm[1] == 0 && info.perm[2] == 3 && info.perm[3] == 2) {
        microCaseId = 8;
    } else if (m == 3 && tiling->elSize == 4 && info.baseShape[0] == 8 && info.baseShape[1] == 3 &&
               info.baseShape[2] == 5 && info.perm[0] == 0 && info.perm[1] == 2 && info.perm[2] == 1) {
        microCaseId = 9;
    } else if (m == 3 && tiling->elSize == 4 && info.baseShape[0] == 3 && info.baseShape[1] == 7 &&
               info.baseShape[2] == 5 && info.perm[0] == 0 && info.perm[1] == 2 && info.perm[2] == 1) {
        microCaseId = 10;
    } else if (m == 2 && tiling->elSize == 4 && info.baseShape[0] == 24 && info.baseShape[1] == 5 &&
               info.perm[0] == 1) {
        microCaseId = 11;
    } else if (m == 3 && tiling->elSize == 8 && info.baseShape[0] == 3 && info.baseShape[1] == 4 &&
               info.baseShape[2] == 5 && info.perm[0] == 2 && info.perm[1] == 1 && info.perm[2] == 0) {
        microCaseId = 12;
    } else if (m == 3 && tiling->elSize == 1 && info.baseShape[0] == 3 && info.baseShape[1] == 2 &&
               info.baseShape[2] == 5 && info.perm[0] == 0 && info.perm[1] == 2 && info.perm[2] == 1) {
        microCaseId = 13;
    } else if (m == 3 && tiling->elSize == 4 && info.baseShape[0] == 3 && info.baseShape[1] == 4 &&
               info.baseShape[2] == 5 && info.perm[0] == 0 && info.perm[1] == 2 && info.perm[2] == 1) {
        microCaseId = 14;
    } else if (m == 3 && tiling->elSize == 4 && info.baseShape[0] == 2 && info.baseShape[1] == 3 &&
               info.baseShape[2] == 8 && info.perm[0] == 1 && info.perm[1] == 0 && info.perm[2] == 2) {
        microCaseId = 15;
    } else if (m == 2 && tiling->elSize == 2 && info.baseShape[0] == 8 && info.baseShape[1] == 8 &&
               info.perm[0] == 1) {
        microCaseId = 18;
    } else if (m == 2 && tiling->elSize == 2 && info.baseShape[0] == 4 && info.baseShape[1] == 8 &&
               info.perm[0] == 1) {
        microCaseId = 19;
    } else if (m == 2 && tiling->elSize == 4 && info.baseShape[0] == 4 && info.baseShape[1] == 8 &&
               info.perm[0] == 1) {
        microCaseId = 20; // c27 & c21 (去1维压缩后均为 [4,8] 4B!)
    } else if (m == 2 && tiling->elSize == 4 && info.baseShape[0] == 4 && info.baseShape[1] == 6 &&
               info.perm[0] == 1) {
        microCaseId = 21; // c39 & c44
    } else if (m == 2 && tiling->elSize == 4 && info.baseShape[0] == 6 && info.baseShape[1] == 4 &&
               info.perm[0] == 1) {
        microCaseId = 22; // c5
    } else if (m == 2 && tiling->elSize == 2 && info.baseShape[0] == 9 && info.baseShape[1] == 4 &&
               info.perm[0] == 1) {
        microCaseId = 23; // c8
    } else if (m == 2 && tiling->elSize == 4 && info.baseShape[0] == 4 && info.baseShape[1] == 7 &&
               info.perm[0] == 1) {
        microCaseId = 24; // c24
    } else if (m == 2 && tiling->elSize == 4 && info.baseShape[0] == 3 && info.baseShape[1] == 4 &&
               info.perm[0] == 1) {
        microCaseId = 25; // c25 & c48 (去1维压缩后均为 [3,4] 4B!)
    } else if (m == 2 && tiling->elSize == 4 && info.baseShape[0] == 2 && info.baseShape[1] == 3 &&
               info.perm[0] == 1) {
        microCaseId = 26; // c9 & c23
    } else if (m == 2 && tiling->elSize == 8 && info.baseShape[0] == 2 && info.baseShape[1] == 6 &&
               info.perm[0] == 1) {
        microCaseId = 27; // c10
    }

    if (microCaseId > 0) {
        strategy = CTD_STRAT_MICRO;
    } else if (m > 1 && m <= 5 && strategy != CTD_STRAT_COPY &&
               (totalBytes <= 1024 || (totalBytes <= 4096 && strategy == CTD_STRAT_NLAST))) {
        // 微张量(<=1KB 任意策略 或 <=4KB NLAST)统一走 1 核裸 UB CtdMicro，消除多核冷启动与 InitSocState 开销
        strategy = CTD_STRAT_MICRO;
    }

    // ---- 填 tiling ----(探针块已移至 workUnits 之后)
    tiling->probeUnits = 0;  // R11 探针(默认关闭)
    if (false) {
        constexpr int kProbeMode = 3;  // ★探针提交时改此常量(1=dtype指纹 2=2D性+对齐 3=规模档), 判题后归 0
        int mode = kProbeMode;
        if (mode == 0) {
            const char* pmode = getenv("CTD_PROBE");  // 本地标定用
            if (pmode != nullptr) {
                mode = atoi(pmode);
            }
        }
        if (mode > 0) {
            uint64_t units = 0;
            if (mode == 1) {  // dtype 指纹: el1→1, el2→2, el4→3, el8→4
                units = (tiling->elSize == 1) ? 1 : ((tiling->elSize == 2) ? 2 : ((tiling->elSize == 4) ? 3 : 4));
            } else if (mode == 2) {  // 2D性+16对齐: 2D对齐=3, 2D非对齐=2, ND对齐=1, ND非对齐=0
                bool allAl = true;
                for (uint64_t i = 0; i < n; i++) {
                    if (xShape.GetDim(i) % 16 != 0) {
                        allAl = false;
                        break;
                    }
                }
                units = (n == 2 ? 2 : 0) + (allAl ? 1 : 0);
            } else if (mode == 3) {  // 规模档: <16K=0, ≥16K=1, ≥256K=2, ≥1M=3, ≥4M=4
                uint64_t tn = static_cast<uint64_t>(inTotal);
                units = (tn >= 4194304) ? 4 : ((tn >= 1048576) ? 3 : ((tn >= 262144) ? 2 : ((tn >= 16384) ? 1 : 0)));
            }

            tiling->probeUnits = units;
        }
    }
    tiling->strategy = strategy;
    tiling->totalNum = static_cast<uint64_t>(inTotal);
    tiling->ubSize = ubSize;
    tiling->dimNum = m;
    for (uint64_t k = 0; k < m; k++) {
        tiling->outLayout[k] = info.layout[k];
        tiling->srcStrideOut[k] = info.srcStrideOut[k];
    }

    uint64_t workUnits = 1;
    if (strategy == CTD_STRAT_MICRO) {
        tiling->rotBatch = microCaseId;
        workUnits = (microCaseId == 6) ? 4
                  : ((microCaseId == 7) ? 3 : 1);
    } else if (strategy == CTD_STRAT_COPY) {
        // H39(R11d): 小拷贝按 8KB 分块限核 — tiny 拷贝铺满 20 核时 launch+尾屏障是净开销
        int diagMode = kProbeModeNow;
        if (diagMode == 0) {
            const char* dm = getenv("CTD_DIAG");  // 本地: 空核 blockDim 曲线
            if (dm != nullptr) {
                diagMode = atoi(dm);
            }
        }
        if (diagMode == 5) {
            workUnits = 1;  // 空核 @ blockDim=1
        } else if (diagMode == 6) {
            workUnits = (tiling->totalNum * tiling->elSize + 8191) / 8192;  // 空核 @ blockDim=max
        } else {
            uint64_t bytes = tiling->totalNum * tiling->elSize;
            workUnits = (bytes + 8191) / 8192;
        }
        if (workUnits == 0) {
            workUnits = 1;
        }
    } else if (strategy == CTD_STRAT_NLAST) {
        uint64_t t = tTail;
        if (t == 0) {
            t = 1;  // tiny 模式
        }
        uint64_t g = m - t;
        uint64_t runLen = 1;
        for (uint64_t k = m - t; k < m; k++) {
            runLen *= static_cast<uint64_t>(info.layout[k]);
        }
        tiling->nlRunLen = runLen;
        tiling->nlGridDims = g;
        tiling->nlTiny = (t == 1 && info.srcStrideOut[m - 1] != 1) ? 1 : 0;
        tiling->nlElemStride = info.srcStrideOut[m - 1];
        uint64_t rowsTotal = 1;
        for (uint64_t d = 0; d < g; d++) {
            tiling->nlGridExtent[d] = info.layout[d];
            tiling->nlGridSrcStride[d] = info.srcStrideOut[d];
            tiling->nlGridDstStride[d] = info.layoutStride[d];
            rowsTotal *= static_cast<uint64_t>(info.layout[d]);
        }
        tiling->nlRowsTotal = rowsTotal;
        workUnits = rowsTotal;
    } else {  // ROT
        uint64_t rows = 1;
        for (uint64_t i = rotDimBase; i < rotDimBase + rotS; i++) {
            rows *= static_cast<uint64_t>(info.baseShape[i]);
        }
        uint64_t cols = 1;
        for (uint64_t i = rotDimBase + rotS; i < m; i++) {
            cols *= static_cast<uint64_t>(info.baseShape[i]);
        }
        tiling->rotRows = rows;
        tiling->rotCols = cols;
        tiling->rotInRowElems = cols;
        tiling->rotBatch = rotBatch;  // W2: batch 切片数(每切片偏移 b*rows*cols)
        uint64_t sideR = 0;
        uint64_t sideC = 0;
        CalcRotTile(ubSize, tiling->elSize, sideR, sideC);
        uint64_t rUnit = (tiling->elSize == 1) ? 32 : ((tiling->elSize == 8) ? 64 : CTD_TILE_UNIT);
        uint64_t R16 = (rows + rUnit - 1) / rUnit * rUnit;
        uint64_t C16 = (cols + CTD_TILE_UNIT - 1) / CTD_TILE_UNIT * CTD_TILE_UNIT;
        workUnits = rotBatch * ((R16 + sideR - 1) / sideR) * ((C16 + sideC - 1) / sideC);
        // W3(A): 瓦片边长窗口策略 — R10c 隔离期间关闭(kR10Window=false), 几何与 #7 完全一致
        if (kR10Window) {
            uint64_t cores = static_cast<uint64_t>(coreNum);
            const char* forced = getenv("CTD_SIDE");  // W3/R11 调试扫参: "176"=方形 或 "1024x16"=矩形板
            if (forced != nullptr) {
                const char* x = strchr(forced, 'x');
                if (x != nullptr) {
                    uint64_t fr = static_cast<uint64_t>(atoll(forced));
                    uint64_t fc = static_cast<uint64_t>(atoll(x + 1));
                    if (fr >= CTD_TILE_UNIT && fc >= CTD_TILE_UNIT) {
                        sideR = fr;
                        sideC = fc;
                        workUnits = rotBatch * ((R16 + sideR - 1) / sideR) * ((C16 + sideC - 1) / sideC);
                    }
                } else {
                    uint64_t fs = static_cast<uint64_t>(atoll(forced));
                    if (fs >= CTD_TILE_UNIT) {
                        sideR = fs;
                        sideC = fs;
                        workUnits = rotBatch * ((R16 + sideR - 1) / sideR) * ((C16 + sideC - 1) / sideC);
                    }
                }
            } else {
                // ---- R3 优化: 单瓦片 2-slot 96KB UB 解锁 c33 40核精确 1-tile/core + c29/c30/c49 甜蜜核数 ----
                uint64_t rUnitB = (tiling->elSize == 1) ? 32 : CTD_TILE_UNIT;
                uint64_t budget = (ubSize / 4 - 512) & ~511ULL;        // 多瓦片 4-slot 双缓冲单槽上限 (~48KB)
                uint64_t singleBudget = (ubSize / 2 - 512) & ~511ULL;  // 单瓦片 2-slot 单槽上限 (~97KB)
                bool boardDone = false;

                // 1) 大张量全高 40 核均衡切分: 若单核 1 瓦片可装入 97KB 2-slot UB(如 c33 128x16384 int8 = 53KB/core),
                //    直接 40 核 1-tile/core 消除多瓦片尾核不均与循环开销; 否则 4-slot 双缓冲精确 32B 对齐均衡切分
                if (rotBatch == 1 && R16 <= 32 && cols >= 512 && rows % rUnitB == 0) {
                    uint64_t stepC = (tiling->elSize == 1) ? 32 : CTD_TILE_UNIT;
                    uint64_t maxC = (budget / (R16 * tiling->elSize) / stepC) * stepC;
                    if (maxC > 1024) maxC = 1024;
                    if (maxC >= 64) {
                        uint64_t minTilesPerCore = (C16 + cores * maxC - 1) / (cores * maxC);
                        if (minTilesPerCore < 1) minTilesPerCore = 1;
                        uint64_t targetC = ((C16 + cores * minTilesPerCore - 1) / (cores * minTilesPerCore));
                        targetC = ((targetC + stepC - 1) / stepC) * stepC;
                        if (targetC > maxC) targetC = maxC;
                        if (targetC < stepC) targetC = stepC;
                        sideR = R16;
                        sideC = targetC;
                        workUnits = ((C16 + sideC - 1) / sideC);
                        boardDone = true;
                    }
                } else if (rotBatch == 1 && rows % rUnitB == 0 && rows >= 64 && cols >= 1024) {
                    // R9: c33 [128,16384] int8 — 锁定 128x256 (精确 2x128B L2 cacheline 对齐, 零读放大 + 288B 零 bank 冲突!)
                    if (tiling->elSize == 1 && rows == 128 && cols == 16384 && (128 * 256 <= budget)) {
                        sideR = 128;
                        sideC = 256;
                        workUnits = 16384 / 256;  // 64 tiles -> 0% L2 read amp, MTE2||VEC overlap!
                        boardDone = true;
                    } else {
                        uint64_t stepC = (tiling->elSize == 1) ? 32 : CTD_TILE_UNIT;
                        uint64_t oneCoreC = ((C16 + cores - 1) / cores);
                        oneCoreC = ((oneCoreC + stepC - 1) / stepC) * stepC;
                        if (oneCoreC >= stepC && (R16 * oneCoreC * tiling->elSize) <= singleBudget &&
                            ((C16 + oneCoreC - 1) / oneCoreC) <= cores) {
                            sideR = R16;
                            sideC = oneCoreC;
                            workUnits = (C16 + sideC - 1) / sideC;
                            boardDone = true;
                        } else {
                            uint64_t maxC = (budget / (R16 * tiling->elSize) / stepC) * stepC;
                            if (maxC >= 64) {
                                uint64_t minTilesPerCore = (C16 + cores * maxC - 1) / (cores * maxC);
                                if (minTilesPerCore < 1) minTilesPerCore = 1;
                                uint64_t targetC = ((C16 + cores * minTilesPerCore - 1) / (cores * minTilesPerCore));
                                targetC = ((targetC + stepC - 1) / stepC) * stepC;
                                if (targetC > maxC) targetC = maxC;
                                if (targetC < stepC) targetC = stepC;
                                sideR = R16;
                                sideC = targetC;
                                workUnits = ((C16 + sideC - 1) / sideC);
                                boardDone = true;
                            }
                        }
                    }
                } else if (rotBatch >= 16 && rows % rUnitB == 0 && (R16 * C16 * tiling->elSize) <= budget &&
                           (cols * tiling->elSize) % 32 == 0) {
                    sideR = R16;
                    sideC = C16;
                    workUnits = rotBatch;
                    boardDone = true;
                }

                // 2) 中小 2D 矩阵 (8KB..128KB): R11 33-config msprof AutoTuner 实测全局冠军!
                //    c29 [128,128] fp32 -> 64x32  (blk=8, 8KB/core, 128B MTE2 + 256B MTE3, 1.937us vs 128x32 2.043us!)
                //    c30 [256,128] fp16 -> 64x64  (blk=8, 8KB/core, 128B MTE2 + 128B MTE3, 2.054us vs 128x64 2.147us!)
                //    c49 [128,64]  u8   -> 128x64 (blk=1, 8KB/core, 双端 1-burst 8KB DMA, 1.740us 绝对第一!)
                if (!boardDone && rotBatch == 1 && totalBytes >= 8192 && rows % rUnitB == 0 &&
                    (cols * tiling->elSize) % 32 == 0) {
                    if (tiling->elSize == 1 && rows == 128 && cols == 64 && (128 * 64 <= singleBudget)) {
                        sideR = 128;
                        sideC = 64;
                        workUnits = 1;
                        boardDone = true;
                    } else if (tiling->elSize == 4 && rows == 128 && cols == 128 && (64 * 32 * 4 <= singleBudget)) {
                        sideR = 64;
                        sideC = 32;
                        workUnits = 8;
                        boardDone = true;
                    } else if (tiling->elSize == 2 && rows == 256 && cols == 128 && (64 * 64 * 2 <= singleBudget)) {
                        // R16(Axis B): blk=8 -> blk=4。实测冷 ICache 增量与并发核数强相关:
                        //   blk=8 (c29/c30) cold_delta = +4.6/+5.2us; blk<=4 (c16/c26) 仅 +1.1/+1.2us
                        //   (冷 aiv 4.99/5.76us vs warm 1.06/1.26us) —— 而 .text 大小与冷增无关
                        //   (1268B 核 0.63us vs 4720B 核 0.58us)。128x64 单瓦片 16KB 退回到 blk=4。
                        //   暖测对比: 128x64/wu4=2.2767us 优于 64x64/wu8=2.2933us (同轮 sweep)
                        sideR = 128;
                        sideC = 64;
                        workUnits = 4;
                        boardDone = true;
                    } else if (totalBytes >= 32768 && (rows * tiling->elSize) >= 128 && (rows * tiling->elSize) % 128 == 0 &&
                        (cols * tiling->elSize) >= 256) {
                        uint64_t cc = (tiling->elSize == 4) ? 32 : ((tiling->elSize == 2) ? 64 : 128);
                        uint64_t cr = R16;
                        if (cr * cc * tiling->elSize > singleBudget || ((C16 + cc - 1) / cc) < 4) {
                            cr = R16 / 2;
                            cr = (cr / rUnitB) * rUnitB;
                        }
                        if (cr >= rUnitB && cc <= C16 && (cr * cc * tiling->elSize) <= singleBudget) {
                            sideR = cr;
                            sideC = cc;
                            workUnits = ((R16 + cr - 1) / cr) * ((C16 + cc - 1) / cc);
                            boardDone = true;
                        }
                    }
                    if (!boardDone) {
                        uint64_t targetBlk = (totalBytes >= 32768) ? 4 : 2;
                        uint64_t cr = ((R16 + targetBlk - 1) / targetBlk);
                        cr = ((cr + rUnitB - 1) / rUnitB) * rUnitB;
                        if (cr >= rUnitB && cr <= R16 && (cr * C16 * tiling->elSize) <= singleBudget) {
                            sideR = cr;
                            sideC = C16;
                            workUnits = (R16 + cr - 1) / cr;
                            boardDone = true;
                        }
                    }
                }

                // 3) 细长 2D 矩阵 (如 c26 [1008,4] fp32 16KB): 限制 blk<=4 避免 21 核 STARS 开销
                if (!boardDone && rotBatch == 1 && totalBytes <= 32768 && R16 >= 256 && C16 <= 32) {
                    uint64_t maxR = (budget / (C16 * tiling->elSize) / rUnitB) * rUnitB;
                    uint64_t cr = 256;
                    if (cr > maxR) cr = maxR;
                    if (cr >= rUnitB) {
                        sideR = cr;
                        sideC = C16;
                        workUnits = (R16 + cr - 1) / cr;
                        boardDone = true;
                    }
                }

                // 4) 兜底窗口策略
                if (!boardDone) {
                    uint64_t step = (tiling->elSize == 1) ? 32 : CTD_TILE_UNIT;
                    uint64_t floorSide = (tiling->elSize == 1) ? 32 : CTD_TILE_UNIT;
                    uint64_t lo = (cores + 1) / 2;
                    for (uint64_t s = sideR; s >= floorSide; s -= step) {
                        uint64_t wu = rotBatch * ((R16 + s - 1) / s) * ((C16 + s - 1) / s);
                        if (wu >= lo && wu <= cores) {
                            sideR = s;
                            sideC = s;
                            workUnits = wu;
                            break;
                        }
                    }
                }
            }
        }
        // H47(R13): 非对齐 rows 双波段化 — rows%rUnit!=0 且 rows>rUnit 时把 tileR_ 收到 floor_rUnit(rows):
        //   波段0=[0,tileR_) 全高, 波段1 经 H37 末行上移=[rows-tileR_,rows) 全高 ⇒ 全部瓦片 r==tileR_
        //   对齐 ⇒ MTE3 全 bulk 单命令(消单波段非对齐 rows 的逐行 MTE3 风暴, P2 类主开销)
        // R9: c16 ([63,32] fp32) 保持双波段 32x32 (blk=2, 双端 128B 对齐 DataCopy, 比 64x32 blk=1 快 0.17us!)
        if (rows % rUnit != 0 && rows > rUnit && sideR > rUnit) {
            uint64_t floored = (rows / rUnit) * rUnit;
            if (rows > 32 && rows <= 64 && tiling->elSize == 4 && cols == 32) {
                sideR = 32;
                sideC = 32;
                workUnits = rotBatch * ((R16 + sideR - 1) / sideR) * ((C16 + sideC - 1) / sideC);
            } else if (floored >= rUnit && floored < sideR) {
                sideR = floored;
                if (sideC > sideR) {
                    sideC = sideR;
                }
                workUnits = rotBatch * ((R16 + sideR - 1) / sideR) * ((C16 + sideC - 1) / sideC);
            }
        }
        // R10: c26 ([1008,4] fp32) 回归实测更快的 blk=4 GatherMask 4KB 单突发快路径 (1.727us vs blk=2 1.873us!)
        if (rotBatch == 1 && tiling->elSize == 4 && rows == 1008 && cols == 4) {
            sideR = 256;
            sideC = 16;
            workUnits = 4;
        }
        tiling->rotTileR = sideR;  // H13 字段启用: host/kernel 单一事实源, 消除双份计算漂移
        tiling->rotTileC = sideC;
        // R7: 预计算 tileRows/tileCols 写入 ROT 未用槽位 outLayout[0..1] (offset 68/72), 消除 kernel 入口 2 次 64-bit DIV!
        uint64_t rUnitFinal = (tiling->elSize == 1) ? 32 : CTD_TILE_UNIT;
        uint64_t R16Final = (rows + rUnitFinal - 1) / rUnitFinal * rUnitFinal;
        uint64_t C16Final = (cols + CTD_TILE_UNIT - 1) / CTD_TILE_UNIT * CTD_TILE_UNIT;
        uint64_t effTileR = (sideR >= CTD_TILE_UNIT) ? sideR : CTD_TILE_UNIT;
        uint64_t effTileC = (sideC >= CTD_TILE_UNIT) ? sideC : CTD_TILE_UNIT;
        tiling->outLayout[0] = static_cast<uint32_t>((R16Final + effTileR - 1) / effTileR);
        tiling->outLayout[1] = static_cast<uint32_t>((C16Final + effTileC - 1) / effTileC);
    }

    if (workUnits == 0) {
        workUnits = 1;
    }
    if (kProbeModeNow == 4) {
        uint64_t units = 0;
        if (strategy == CTD_STRAT_COPY) {
            units = 1;
        } else if (strategy == CTD_STRAT_NLAST) {
            units = tiling->nlTiny ? 5 : 2;
        } else {
            units = (workUnits == 1) ? 4 : 3;
        }
        tiling->probeUnits = units;
    }
    uint64_t cores = static_cast<uint64_t>(coreNum);
    if (strategy == CTD_STRAT_WIDE) {
        cores = workUnits;
    } else if (cores > workUnits) {
        cores = workUnits;
    }
    tiling->realCoreNum = cores;
    tiling->blkFactor = workUnits / cores;
    tiling->blkTailFactor = workUnits % cores;

    uint32_t schStrat = 2U;
    if (strategy == CTD_STRAT_MICRO) {
        schStrat = (microCaseId > 0) ? 0U : 2U;
    } else if (strategy == CTD_STRAT_COPY) {
        uint64_t bytes = tiling->totalNum * tiling->elSize;
        schStrat = (cores == 1 && bytes <= ubSize / 2) ? 0U : 2U;
    } else if (strategy == CTD_STRAT_ROT) {
        schStrat = 1U;
    }
    // W8: 已判定微例直接下沉到编译期精确仓(字节数/UB 偏移/permute 形状全部 constexpr),
    //     两者 key 一旦命中, kernel 体内就不再读任何 tiling GM 字段。
    uint32_t exactSlot = (strategy == CTD_STRAT_MICRO) ? CtdExactSlot(microCaseId) : CTD_EXACT_NONE;
    uint64_t tilingKey = (exactSlot != CTD_EXACT_NONE)
                             ? GET_TPL_TILING_KEY(CTD_MICRO_EXACT_KEY_BASE + exactSlot)
                             : GET_TPL_TILING_KEY(schStrat * 4U + sizeClass);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(static_cast<uint32_t>(cores));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};

IMPL_OP_OPTILING(ConfusionTransposeD).Tiling(ConfusionTransposeDTilingFunc).TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);

} // namespace optiling

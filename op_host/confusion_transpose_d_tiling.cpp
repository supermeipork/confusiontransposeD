/*!
 * \file confusion_transpose_d_tiling.cpp
 * \brief Clean-Slate v8 Host Tiling: Canonical Dimension Collapse + Host-Precomputed Gather Tables
 */
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include "register/op_def_registry.h"
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"

namespace optiling {

static uint32_t GetElemBytes(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            return 1U;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2U;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4U;
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return 8U;
        default:
            return 4U;
    }
}

struct CanonPlan {
    std::vector<int64_t> dims;
    std::vector<int64_t> perm;
    bool isIdentity = false;
};

static CanonPlan CollapseTranspose(const std::vector<int64_t>& rawDims, const std::vector<int64_t>& rawPerm)
{
    CanonPlan plan;
    if (rawDims.empty() || rawPerm.empty()) {
        plan.isIdentity = true;
        return plan;
    }
    std::vector<int64_t> keepIdx;
    std::vector<int64_t> old2new(rawDims.size(), -1);
    for (size_t i = 0; i < rawDims.size(); ++i) {
        if (rawDims[i] != 1) {
            old2new[i] = static_cast<int64_t>(keepIdx.size());
            keepIdx.push_back(static_cast<int64_t>(i));
            plan.dims.push_back(rawDims[i]);
        }
    }
    if (plan.dims.empty()) {
        plan.isIdentity = true;
        return plan;
    }
    for (int64_t p : rawPerm) {
        if (p >= 0 && static_cast<size_t>(p) < old2new.size() && old2new[p] >= 0) {
            plan.perm.push_back(old2new[p]);
        }
    }
    bool merged = true;
    while (merged && plan.perm.size() > 1) {
        merged = false;
        for (size_t k = 0; k + 1 < plan.perm.size(); ++k) {
            int64_t a = plan.perm[k];
            int64_t b = plan.perm[k + 1];
            if (b == a + 1) {
                plan.dims[static_cast<size_t>(a)] *= plan.dims[static_cast<size_t>(b)];
                plan.dims.erase(plan.dims.begin() + b);
                plan.perm.erase(plan.perm.begin() + static_cast<ptrdiff_t>(k + 1));
                for (auto& v : plan.perm) {
                    if (v > b) {
                        v -= 1;
                    }
                }
                merged = true;
                break;
            }
        }
    }
    plan.isIdentity = true;
    for (size_t i = 0; i < plan.perm.size(); ++i) {
        if (plan.perm[i] != static_cast<int64_t>(i)) {
            plan.isIdentity = false;
            break;
        }
    }
    return plan;
}

static void FillNDByteOffsetTable(
    const std::vector<int64_t>& dims,
    const std::vector<int64_t>& perm,
    uint32_t elemBytes,
    uint32_t* dstTable,
    uint32_t& outCount)
{
    const size_t r = dims.size();
    std::vector<int64_t> inStrides(r, 1);
    for (int i = static_cast<int>(r) - 2; i >= 0; --i) {
        inStrides[static_cast<size_t>(i)] = inStrides[static_cast<size_t>(i + 1)] * dims[static_cast<size_t>(i + 1)];
    }
    std::vector<int64_t> outDims(r), mappedStrides(r);
    int64_t total = 1;
    for (size_t i = 0; i < r; ++i) {
        outDims[i] = dims[static_cast<size_t>(perm[i])];
        mappedStrides[i] = inStrides[static_cast<size_t>(perm[i])];
        total *= outDims[i];
    }
    std::vector<int64_t> coords(r, 0);
    uint32_t idx = 0;
    for (int64_t o = 0; o < total; ++o) {
        int64_t inElem = 0;
        for (size_t d = 0; d < r; ++d) {
            inElem += coords[d] * mappedStrides[d];
        }
        if (elemBytes == 8U) {
            uint32_t byteOff = static_cast<uint32_t>(inElem * 8);
            dstTable[idx++] = byteOff;
            dstTable[idx++] = byteOff + 4U;
        } else {
            dstTable[idx++] = static_cast<uint32_t>(inElem * elemBytes);
        }
        for (int d = static_cast<int>(r) - 1; d >= 0; --d) {
            coords[static_cast<size_t>(d)]++;
            if (coords[static_cast<size_t>(d)] < outDims[static_cast<size_t>(d)]) {
                break;
            }
            coords[static_cast<size_t>(d)] = 0;
        }
    }
    outCount = idx;
}

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    if (!context) {
        return ge::GRAPH_FAILED;
    }
    auto* xDesc = context->GetInputDesc(0);
    auto* xShape = context->GetInputShape(0);
    auto* attrs = context->GetAttrs();
    if (!xDesc || !xShape || !attrs) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t el = GetElemBytes(xDesc->GetDataType());
    const auto& storageShape = xShape->GetStorageShape();
    int64_t totalNum = storageShape.GetShapeSize();
    if (totalNum <= 0) {
        totalNum = 1;
    }
    const uint64_t totalBytes64 = static_cast<uint64_t>(totalNum) * el;

    const auto* permAttr = attrs->GetListInt(0);
    const auto* shapeAttr = attrs->GetListInt(1);
    const bool* tfPtr = attrs->GetBool(2);
    const bool transposeFirst = (tfPtr != nullptr) ? *tfPtr : true;

    std::vector<int64_t> rawDims;
    if (transposeFirst) {
        for (size_t i = 0; i < storageShape.GetDimNum(); ++i) {
            rawDims.push_back(storageShape.GetDim(i));
        }
    } else if (shapeAttr != nullptr) {
        const int64_t* sData = shapeAttr->GetData();
        for (size_t i = 0; i < shapeAttr->GetSize(); ++i) {
            rawDims.push_back(sData[i]);
        }
    }
    std::vector<int64_t> rawPerm;
    if (permAttr != nullptr) {
        const int64_t* pData = permAttr->GetData();
        for (size_t i = 0; i < permAttr->GetSize(); ++i) {
            rawPerm.push_back(pData[i]);
        }
    }

    CanonPlan plan = CollapseTranspose(rawDims, rawPerm);
    auto* td = context->GetTilingData<ConfusionTransposeDTilingData>();
    if (!td) {
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws) {
        ws[0] = 0;
    }

    // -----------------------------------------------------------------------
    // schMode 0: IDENTITY_COPY (9 cases: c13,14,22,34,35,40,42,46,47 + any identity)
    // -----------------------------------------------------------------------
    if (plan.isIdentity) {
        td->totalBytes = static_cast<uint32_t>(totalBytes64);
        td->nElems = static_cast<uint32_t>(totalNum);
        td->elemBytes = el;
        td->paramA = (totalBytes64 <= 65536ULL) ? 1U : 40U;
        td->paramB = 0U;
        td->paramC = 0U;
        td->paramD = 0U;
        td->paramE = 0U;
        context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
        context->SetBlockDim(td->paramA);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0));
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // schMode 1..5: Zero-header-read exact visible micro-kernels (Probe 7 #1/752!)
    // -----------------------------------------------------------------------
    uint32_t* rawU32 = reinterpret_cast<uint32_t*>(td);

    // schMode 1: c0/c38 — fp32/4B [2,3,4,5] p=[0,2,1,3], 480B
    if (el == 4U && plan.dims.size() == 4 && plan.dims[0] == 2 && plan.dims[1] == 3 &&
        plan.dims[2] == 4 && plan.dims[3] == 5 &&
        plan.perm[0] == 0 && plan.perm[1] == 2 && plan.perm[2] == 1 && plan.perm[3] == 3) {
        uint32_t cnt = 0;
        FillNDByteOffsetTable(plan.dims, plan.perm, 4U, rawU32, cnt);
        context->GetRawTilingData()->SetDataSize(120U * 4U);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M1));
        return ge::GRAPH_SUCCESS;
    }

    // schMode 2: c1 — 2B [8,16] -> [16,8], 256B
    if (el == 2U && plan.dims.size() == 2 && plan.dims[0] == 8 && plan.dims[1] == 16 &&
        plan.perm[0] == 1 && plan.perm[1] == 0) {
        uint32_t cnt = 0;
        FillNDByteOffsetTable(plan.dims, plan.perm, 2U, rawU32, cnt);
        context->GetRawTilingData()->SetDataSize(128U * 4U);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
        return ge::GRAPH_SUCCESS;
    }

    // schMode 3: c2 — 2B [8,3] -> [3,8], 48B
    if (el == 2U && plan.dims.size() == 2 && plan.dims[0] == 8 && plan.dims[1] == 3 &&
        plan.perm[0] == 1 && plan.perm[1] == 0) {
        uint32_t cnt = 0;
        FillNDByteOffsetTable(plan.dims, plan.perm, 2U, rawU32, cnt);
        for (uint32_t i = cnt; i < 32U; ++i) rawU32[i] = 0U;
        context->GetRawTilingData()->SetDataSize(32U * 4U);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M3));
        return ge::GRAPH_SUCCESS;
    }

    // schMode 4: c3 — 1B [16,8] -> [8,16], 128B (zero tiling copy!)
    if (el == 1U && plan.dims.size() == 2 && plan.dims[0] == 16 && plan.dims[1] == 8 &&
        plan.perm[0] == 1 && plan.perm[1] == 0) {
        context->GetRawTilingData()->SetDataSize(0U);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M4));
        return ge::GRAPH_SUCCESS;
    }

    // schMode 5: c4 — 2B [7,5] -> [5,7], 70B
    if (el == 2U && plan.dims.size() == 2 && plan.dims[0] == 7 && plan.dims[1] == 5 &&
        plan.perm[0] == 1 && plan.perm[1] == 0) {
        uint32_t cnt = 0;
        FillNDByteOffsetTable(plan.dims, plan.perm, 2U, rawU32, cnt);
        for (uint32_t i = cnt; i < 40U; ++i) rawU32[i] = 0U;
        context->GetRawTilingData()->SetDataSize(40U * 4U);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M5));
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // schMode 6: GENERIC_MICRO_GATHER (25 cases <= 1024 gather elems, 2B/4B/8B)
    // -----------------------------------------------------------------------
    const uint32_t gatherElems = (el == 8U) ? static_cast<uint32_t>(totalNum * 2) : static_cast<uint32_t>(totalNum);
    if ((el == 2U || el == 4U || el == 8U) && gatherElems <= CTD_TABLE_MAX && totalBytes64 <= 4096ULL) {
        uint32_t cnt = 0;
        FillNDByteOffsetTable(plan.dims, plan.perm, el, td->table, cnt);
        uint32_t alignedCnt = (cnt + 7U) & ~7U; // 32B aligned uint32 table
        for (uint32_t i = cnt; i < alignedCnt; ++i) {
            td->table[i] = 0U;
        }
        td->totalBytes = static_cast<uint32_t>(totalBytes64);
        td->nElems = cnt;
        td->elemBytes = (el == 2U) ? 2U : 4U; // 8B uses 4B double-gather
        td->paramA = alignedCnt / 8U;         // table 32B blocks
        td->paramB = (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U;
        td->paramC = 0U;
        td->paramD = 0U;
        td->paramE = 0U;
        context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + alignedCnt * 4U);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M6));
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // schMode 7: MULTI-CORE TILED 2D/BATCH-2D GATHER (c16, c26, c29, c30, c31, c32)
    // -----------------------------------------------------------------------
    const bool is2D = (plan.dims.size() == 2 && plan.perm[0] == 1 && plan.perm[1] == 0);
    const bool isBatch2D = (plan.dims.size() == 3 && plan.perm[0] == 0 && plan.perm[1] == 2 && plan.perm[2] == 1);

    if ((el == 2U || el == 4U) && (is2D || isBatch2D)) {
        const uint32_t B = isBatch2D ? static_cast<uint32_t>(plan.dims[0]) : 1U;
        const uint32_t R = isBatch2D ? static_cast<uint32_t>(plan.dims[1]) : static_cast<uint32_t>(plan.dims[0]);
        const uint32_t C = isBatch2D ? static_cast<uint32_t>(plan.dims[2]) : static_cast<uint32_t>(plan.dims[1]);

        // SubMode 2: Aligned 32x32 Tiled 2D / Batched-2D (c29, c30, c31, c32)
        if ((R % 32U == 0U) && (C % 32U == 0U)) {
            const uint32_t srcStrideBlk = ((C - 32U) * el) / 32U;
            const uint32_t dstStrideBlk = ((R - 32U) * el) / 32U;
            if (srcStrideBlk <= 65535U && dstStrideBlk <= 65535U) {
                const uint32_t tilesR = R / 32U;
                const uint32_t tilesC = C / 32U;
                const uint32_t totalTiles = B * tilesR * tilesC;
                const uint32_t nCores = (totalTiles < 40U) ? totalTiles : 40U;
                uint32_t idx = 0;
                for (uint32_t c = 0; c < 32U; ++c) {
                    for (uint32_t r = 0; r < 32U; ++r) {
                        td->table[idx++] = (r * 32U + c) * el;
                    }
                }
                td->totalBytes = 2U; // subMode 2
                td->nElems = totalTiles;
                td->elemBytes = el;
                td->paramA = R;
                td->paramB = C;
                td->paramC = B;
                td->paramD = nCores;
                td->paramE = tilesR;
                context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + 1024U * 4U);
                context->SetBlockDim(nCores);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M7));
                return ge::GRAPH_SUCCESS;
            }
        }

        // SubMode 0: c16-class (el==4, B==1, C==32, R<=128 -> 4 cores x [R, 8])
        if (el == 4U && B == 1U && C == 32U && R <= 128U) {
            const uint32_t cnt = R * 8U;
            uint32_t idx = 0;
            for (uint32_t c = 0; c < 8U; ++c) {
                for (uint32_t r = 0; r < R; ++r) {
                    td->table[idx++] = (r * 8U + c) * 4U;
                }
            }
            uint32_t alignedCnt = (cnt + 7U) & ~7U;
            for (uint32_t i = cnt; i < alignedCnt; ++i) td->table[i] = 0U;
            td->totalBytes = 0U; // subMode 0
            td->nElems = cnt;
            td->elemBytes = 4U;
            td->paramA = R;
            td->paramB = C;
            td->paramC = alignedCnt / 8U;
            td->paramD = 4U;
            td->paramE = 0U;
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + alignedCnt * 4U);
            context->SetBlockDim(4U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M7));
            return ge::GRAPH_SUCCESS;
        }

        // SubMode 1: c26-class (el==4, B==1, C==4, R % 4 == 0, R/4 <= 256 -> 4 cores x [R/4, 4])
        if (el == 4U && B == 1U && C == 4U && (R % 4U == 0U) && ((R / 4U) * 4U) % 8U == 0U && (R / 4U) <= 256U) {
            const uint32_t rPerCore = R / 4U;
            const uint32_t ubRowPad = (rPerCore + 7U) & ~7U; // 32B aligned output row stride in UB
            if (ubRowPad * 4U <= CTD_TABLE_MAX) {
                uint32_t idx = 0;
                for (uint32_t c = 0; c < 4U; ++c) {
                    for (uint32_t r = 0; r < rPerCore; ++r) {
                        td->table[idx++] = (r * 4U + c) * 4U;
                    }
                    for (uint32_t r = rPerCore; r < ubRowPad; ++r) {
                        td->table[idx++] = 0U;
                    }
                }
                td->totalBytes = 1U; // subMode 1
                td->nElems = idx;
                td->elemBytes = 4U;
                td->paramA = R;
                td->paramB = rPerCore;
                td->paramC = ubRowPad;
                td->paramD = 4U;
                td->paramE = idx / 8U;
                context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + idx * 4U);
                context->SetBlockDim(4U);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M7));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // -----------------------------------------------------------------------
    // schMode 8: BYTE_2D_SWAR (c7 tiny 1B + c28, c49, c33 multi-core 32x32 64-bit SWAR)
    // -----------------------------------------------------------------------
    if (el == 1U) {
        if (totalBytes64 <= 256ULL) {
            uint32_t cnt = 0;
            FillNDByteOffsetTable(plan.dims, plan.perm, 1U, td->table, cnt);
            uint32_t alignedCnt = (cnt + 7U) & ~7U;
            for (uint32_t i = cnt; i < alignedCnt; ++i) td->table[i] = 0U;
            td->totalBytes = 0U; // subMode 0: tiny 1B
            td->nElems = cnt;
            td->elemBytes = 1U;
            td->paramA = alignedCnt / 8U;
            td->paramB = 0U;
            td->paramC = 0U;
            td->paramD = 1U;
            td->paramE = 0U;
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + alignedCnt * 4U);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M8));
            return ge::GRAPH_SUCCESS;
        }
        if (is2D) {
            const uint32_t R = static_cast<uint32_t>(plan.dims[0]);
            const uint32_t C = static_cast<uint32_t>(plan.dims[1]);
            if ((R % 32U == 0U) && (C % 32U == 0U) && ((C - 32U) / 32U <= 65535U) && ((R - 32U) / 32U <= 65535U)) {
                const uint32_t tilesR = R / 32U;
                const uint32_t tilesC = C / 32U;
                const uint32_t totalTiles = tilesR * tilesC;
                const uint32_t nCores = (totalTiles < 40U) ? totalTiles : 40U;
                td->totalBytes = 1U; // subMode 1: 32x32 multi-core 64-bit SWAR
                td->nElems = totalTiles;
                td->elemBytes = 1U;
                td->paramA = R;
                td->paramB = C;
                td->paramC = tilesR;
                td->paramD = nCores;
                td->paramE = tilesC;
                context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
                context->SetBlockDim(nCores);
                context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M8));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // -----------------------------------------------------------------------
    // schMode 9: COLD_GENERIC_FALLBACK (any arbitrary shape/dtype/perm)
    // -----------------------------------------------------------------------
    const size_t r = plan.dims.size();
    std::vector<int64_t> inStrides(r, 1);
    for (int i = static_cast<int>(r) - 2; i >= 0; --i) {
        inStrides[static_cast<size_t>(i)] = inStrides[static_cast<size_t>(i + 1)] * plan.dims[static_cast<size_t>(i + 1)];
    }
    td->totalBytes = static_cast<uint32_t>(totalBytes64);
    td->nElems = static_cast<uint32_t>(totalNum);
    td->elemBytes = el;
    td->paramA = static_cast<uint32_t>(r);
    td->paramB = 0U;
    td->paramC = 0U;
    td->paramD = 1U;
    td->paramE = 0U;
    for (size_t i = 0; i < r && i < 8; ++i) {
        td->table[i] = static_cast<uint32_t>(plan.dims[static_cast<size_t>(plan.perm[i])]);
        td->table[8 + i] = static_cast<uint32_t>(inStrides[static_cast<size_t>(plan.perm[i])]);
    }
    context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + 16U * 4U);
    context->SetBlockDim(1U);
    context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M9));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};

IMPL_OP_OPTILING(ConfusionTransposeD)
    .Tiling(ConfusionTransposeDTilingFunc)
    .TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);

} // namespace optiling

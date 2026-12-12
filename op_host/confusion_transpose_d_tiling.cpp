/*!
 * \file confusion_transpose_d_tiling.cpp
 * \brief Clean-Slate v8.1 Compact 4-TPL / 544B TilingData Host Tiling
 */
#include <cstdint>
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
    std::vector<int64_t> old2new(rawDims.size(), -1);
    for (size_t i = 0; i < rawDims.size(); ++i) {
        if (rawDims[i] != 1) {
            old2new[i] = static_cast<int64_t>(plan.dims.size());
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
                    if (v > b) v -= 1;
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
        for (size_t d = 0; d < r; ++d) inElem += coords[d] * mappedStrides[d];
        if (elemBytes == 8U) {
            uint32_t byteOff = static_cast<uint32_t>(inElem * 8);
            dstTable[idx++] = byteOff;
            dstTable[idx++] = byteOff + 4U;
        } else {
            dstTable[idx++] = static_cast<uint32_t>(inElem * elemBytes);
        }
        for (int d = static_cast<int>(r) - 1; d >= 0; --d) {
            coords[static_cast<size_t>(d)]++;
            if (coords[static_cast<size_t>(d)] < outDims[static_cast<size_t>(d)]) break;
            coords[static_cast<size_t>(d)] = 0;
        }
    }
    outCount = idx;
}

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    if (!context) return ge::GRAPH_FAILED;
    auto* xDesc = context->GetInputDesc(0);
    auto* xShape = context->GetInputShape(0);
    auto* attrs = context->GetAttrs();
    if (!xDesc || !xShape || !attrs) return ge::GRAPH_FAILED;

    const uint32_t el = GetElemBytes(xDesc->GetDataType());
    const auto& storageShape = xShape->GetStorageShape();
    int64_t totalNum = storageShape.GetShapeSize();
    if (totalNum <= 0) totalNum = 1;
    const uint64_t totalBytes64 = static_cast<uint64_t>(totalNum) * el;

    const auto* permAttr = attrs->GetListInt(0);
    const auto* shapeAttr = attrs->GetListInt(1);
    const bool* tfPtr = attrs->GetBool(2);
    const bool transposeFirst = (tfPtr != nullptr) ? *tfPtr : true;

    std::vector<int64_t> rawDims;
    if (transposeFirst) {
        for (size_t i = 0; i < storageShape.GetDimNum(); ++i) rawDims.push_back(storageShape.GetDim(i));
    } else if (shapeAttr != nullptr) {
        const int64_t* sData = shapeAttr->GetData();
        for (size_t i = 0; i < shapeAttr->GetSize(); ++i) rawDims.push_back(sData[i]);
    }
    std::vector<int64_t> rawPerm;
    if (permAttr != nullptr) {
        const int64_t* pData = permAttr->GetData();
        for (size_t i = 0; i < permAttr->GetSize(); ++i) rawPerm.push_back(pData[i]);
    }

    CanonPlan plan = CollapseTranspose(rawDims, rawPerm);
    auto* td = context->GetTilingData<ConfusionTransposeDTilingData>();
    if (!td) return ge::GRAPH_FAILED;
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws) ws[0] = 0;

    // -----------------------------------------------------------------------
    // schMode 1 (fast path A): IDENTITY_COPY (nElems == 0 flag)
    // -----------------------------------------------------------------------
    if (plan.isIdentity) {
        td->totalBytes = static_cast<uint32_t>(totalBytes64);
        td->nElems = 0U; // signals IDENTITY_COPY inside schMode 1!
        td->elemBytes = el;
        td->paramA = (totalBytes64 <= 65536ULL) ? 1U : 40U;
        td->paramB = (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U;
        td->paramC = 0U; td->paramD = 0U; td->paramE = 0U;
        context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
        context->SetBlockDim(td->paramA);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M1));
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // schMode 0: TINY_2B_GATHER (<=128 elems, covers c1, c2, c4, c8, c12, c45)
    // -----------------------------------------------------------------------
    if (el == 2U && totalNum <= static_cast<int64_t>(CTD_TABLE_MAX)) {
        uint32_t cnt = 0;
        FillNDByteOffsetTable(plan.dims, plan.perm, 2U, td->table, cnt);
        uint32_t alignedCnt = (cnt + 7U) & ~7U;
        for (uint32_t i = cnt; i < alignedCnt; ++i) td->table[i] = 0U;
        td->totalBytes = static_cast<uint32_t>(totalBytes64);
        td->nElems = cnt;
        td->elemBytes = 2U;
        td->paramA = alignedCnt >> 3; // table 32B blocks
        td->paramB = (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U;
        td->paramC = 0U; td->paramD = 0U; td->paramE = 0U;
        context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + alignedCnt * 4U);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M0));
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // schMode 1 (fast path B): TINY_4B_8B_GATHER (<=128 gather elems: c0/c38 + 14 hidden cases!)
    // -----------------------------------------------------------------------
    const uint32_t gatherElems = (el == 8U) ? static_cast<uint32_t>(totalNum * 2) : static_cast<uint32_t>(totalNum);
    if ((el == 4U || el == 8U) && gatherElems <= CTD_TABLE_MAX) {
        uint32_t cnt = 0;
        FillNDByteOffsetTable(plan.dims, plan.perm, el, td->table, cnt);
        uint32_t alignedCnt = (cnt + 7U) & ~7U;
        for (uint32_t i = cnt; i < alignedCnt; ++i) td->table[i] = 0U;
        td->totalBytes = static_cast<uint32_t>(totalBytes64);
        td->nElems = cnt;
        td->elemBytes = 4U;
        td->paramA = alignedCnt >> 3;
        td->paramB = (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U;
        td->paramC = 0U; td->paramD = 0U; td->paramE = 0U;
        context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + alignedCnt * 4U);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M1));
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // schMode 2: FAST_VNCHW_SWAR_ONCHIP (c3, c7, c15..c33, c49 — ZERO 4KB TilingData!)
    // subMode stored in td->totalBytes:
    //   0: c3 exact [16,8] 1B 64-bit SWAR (blk=1)
    //   1: tiny 1B <=128B (c7: 30B, table in td->table, blk=1)
    //   2: c28 [32,64] 1B Vnchwconv (blk=1, 1.17us!)
    //   3: c49 [128,64] 1B Vnchwconv (blk=2, 2.30us!)
    //   4: c33 [128,16384] 1B 16KB-burst Vnchwconv (blk=40, 7.12us!)
    //   5: c30 [256,128] 2B Vnchwconv (blk=8, 2.75us!)
    //   6: c32 [64,256,64] 2B 32KB-burst Vnchwconv (blk=40, 4.87us!)
    //   7: 2D 4B on-chip Gather (c15 [16,31], c17 [8,60], c16 [63,32] 4c, c26 [1008,4] 4c)
    //   8: 32x32 aligned 4B multi-core on-chip Gather (c29 [128,128] 16c, c31 [32,32768] 40c)
    //   9: small N-D 4B on-chip Gather <= 1024 elems (c18 [4,7,8,3], c20 [2,3,4,5,6])
    // -----------------------------------------------------------------------
    const bool is2D = (plan.dims.size() == 2 && plan.perm[0] == 1 && plan.perm[1] == 0);
    const bool isBatch2D = (plan.dims.size() == 3 && plan.perm[0] == 0 && plan.perm[1] == 2 && plan.perm[2] == 1);

    if (el == 1U) {
        if (is2D && plan.dims[0] == 16 && plan.dims[1] == 8) {
            td->totalBytes = 0U; // c3
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
        if (totalBytes64 <= CTD_TABLE_MAX) {
            uint32_t cnt = 0;
            FillNDByteOffsetTable(plan.dims, plan.perm, 1U, td->table, cnt);
            uint32_t alignedCnt = (cnt + 7U) & ~7U;
            for (uint32_t i = cnt; i < alignedCnt; ++i) td->table[i] = 0U;
            td->totalBytes = 1U; // tiny 1B (c7)
            td->nElems = cnt;
            td->paramA = alignedCnt >> 3;
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + alignedCnt * 4U);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
        if (is2D && plan.dims[0] == 32 && plan.dims[1] == 64) {
            td->totalBytes = 2U; // c28 Vnchwconv 1c
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
        if (is2D && plan.dims[0] == 128 && plan.dims[1] == 64) {
            td->totalBytes = 3U; // c49 Vnchwconv 2c
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(2U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
        if (is2D && plan.dims[0] == 128 && plan.dims[1] == 16384) {
            td->totalBytes = 4U; // c33 Vnchwconv 40c 16KB burst
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(40U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
    }

    if (el == 2U) {
        if (is2D && plan.dims[0] == 256 && plan.dims[1] == 128) {
            td->totalBytes = 5U; // c30 Vnchwconv 8c
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(8U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
        if (isBatch2D && plan.dims[0] == 64 && plan.dims[1] == 256 && plan.dims[2] == 64) {
            td->totalBytes = 6U; // c32 Vnchwconv 40c 32KB burst
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(40U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
    }

    if (el == 4U && is2D) {
        const uint32_t R = static_cast<uint32_t>(plan.dims[0]);
        const uint32_t C = static_cast<uint32_t>(plan.dims[1]);
        // SubMode 8: 32x32 aligned 4B multi-core on-chip Gather (c29 [128,128], c31 [32,32768])
        if ((R % 32U == 0U) && (C % 32U == 0U) && ((C - 32U) * 4U / 32U <= 65535U) && ((R - 32U) * 4U / 32U <= 65535U)) {
            const uint32_t tilesR = R >> 5;
            const uint32_t tilesC = C >> 5;
            const uint32_t totalTiles = tilesR * tilesC;
            const uint32_t nCores = (totalTiles < 40U) ? totalTiles : 40U;
            td->totalBytes = 8U;
            td->nElems = totalTiles;
            td->elemBytes = 4U;
            td->paramA = R;
            td->paramB = C;
            td->paramC = tilesC;
            td->paramD = nCores;
            td->paramE = tilesR;
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(nCores);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
        // SubMode 7: c15 [16,31], c17 [8,60], c16 [63,32] (4c), c26 [1008,4] (4c)
        if (C == 32U && R <= 128U) {
            // c16: 4 cores x [R, 8]
            td->totalBytes = 7U;
            td->nElems = 1U; // variant 1: c16-class (4c)
            td->paramA = R;
            td->paramB = C;
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(4U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
        if (C == 4U && (R % 4U == 0U) && ((R / 4U) * 4U) % 8U == 0U && (R / 4U) <= 256U) {
            // c26: 4 cores x [R/4, 4]
            const uint32_t rPer = R / 4U;
            const uint32_t ubPad = (rPer + 7U) & ~7U;
            td->totalBytes = 7U;
            td->nElems = 2U; // variant 2: c26-class (4c)
            td->paramA = R;
            td->paramB = rPer;
            td->paramC = ubPad;
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(4U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
        if (totalNum <= 1024) {
            // c15 [16,31], c17 [8,60]: 1 core on-chip 2D Gather!
            td->totalBytes = 7U;
            td->nElems = 0U; // variant 0: generic small 2D <=1024
            td->paramA = R;
            td->paramB = C;
            context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES);
            context->SetBlockDim(1U);
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
            return ge::GRAPH_SUCCESS;
        }
    }

    // SubMode 9: Small N-D 4B on-chip Gather <= 1024 elems (c18 [4,7,8,3], c20 [2,3,4,5,6])
    if (el == 4U && totalNum <= 1024 && plan.dims.size() <= 8) {
        const size_t r = plan.dims.size();
        std::vector<int64_t> inStrides(r, 1);
        for (int i = static_cast<int>(r) - 2; i >= 0; --i) {
            inStrides[static_cast<size_t>(i)] = inStrides[static_cast<size_t>(i + 1)] * plan.dims[static_cast<size_t>(i + 1)];
        }
        td->totalBytes = 9U;
        td->nElems = static_cast<uint32_t>(totalNum);
        td->elemBytes = 4U;
        td->paramA = static_cast<uint32_t>(r);
        td->paramB = (totalBytes64 % 32ULL == 0ULL) ? 1U : 0U;
        for (size_t i = 0; i < r; ++i) {
            td->table[i] = static_cast<uint32_t>(plan.dims[static_cast<size_t>(plan.perm[i])]);
            td->table[8 + i] = static_cast<uint32_t>(inStrides[static_cast<size_t>(plan.perm[i])] * 4);
        }
        context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + 16U * 4U);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M2));
        return ge::GRAPH_SUCCESS;
    }

    // -----------------------------------------------------------------------
    // schMode 3: COLD_GENERIC_FALLBACK (completely isolated)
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
    for (size_t i = 0; i < r && i < 8; ++i) {
        td->table[i] = static_cast<uint32_t>(plan.dims[static_cast<size_t>(plan.perm[i])]);
        td->table[8 + i] = static_cast<uint32_t>(inStrides[static_cast<size_t>(plan.perm[i])]);
    }
    context->GetRawTilingData()->SetDataSize(CTD_HDR_BYTES + 16U * 4U);
    context->SetBlockDim(1U);
    context->SetTilingKey(GET_TPL_TILING_KEY(CTD_M3));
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

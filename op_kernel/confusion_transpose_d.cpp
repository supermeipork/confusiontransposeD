/*!
 * \file confusion_transpose_d.cpp
 * \brief ConfusionTransposeD 算子 kernel 入口 (R4: 零 264B 栈零初始化 + 直达 MICRO/COPY/ROT 快路径)
 *
 * schMode = dtype 宽度类别: 0=1B, 1=2B, 2=4B, 3=8B
 */

#include "confusion_transpose_d.h"

using namespace AscendC;

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;

    __gm__ const uint8_t* tp = (__gm__ const uint8_t*)tiling;
    uint64_t strat = *(__gm__ const uint64_t*)(tp + 0);

    // 1) 微测点零栈快路径: 零 264B 结构体清零、零 TPipe、零 ICachePreLoad 停顿
    if (strat == CTD_STRAT_MICRO) {
        uint64_t totalNum = *(__gm__ const uint64_t*)(tp + 8);
        uint32_t caseId = *(__gm__ const uint32_t*)(tp + 60);
        if constexpr (schMode == 0) {
            NsConfusionTransposeD::CtdMicro<int8_t>::Run(x, y, totalNum, caseId, tp);
        } else if constexpr (schMode == 1) {
            NsConfusionTransposeD::CtdMicro<int16_t>::Run(x, y, totalNum, caseId, tp);
        } else if constexpr (schMode == 2) {
            NsConfusionTransposeD::CtdMicro<int32_t>::Run(x, y, totalNum, caseId, tp);
        } else if constexpr (schMode == 3) {
            NsConfusionTransposeD::CtdMicro<int64_t>::Run(x, y, totalNum, caseId, tp);
        }
        return;
    }

    // 2) 单核小恒等拷贝零栈零除法快路径 (c13/c14/c22/c34/c35/c40/c42/c46/c47)
    if (strat == CTD_STRAT_COPY) {
        uint64_t totalNum = *(__gm__ const uint64_t*)(tp + 8);
        uint64_t ubSize = *(__gm__ const uint64_t*)(tp + 16);
        uint64_t bytes = totalNum * (1ULL << schMode);
        int64_t blkNum = GetBlockNum();
        if (blkNum <= 1 && bytes <= ubSize / 2) {
            if (GetBlockIdx() == 0 && bytes > 0) {
                if constexpr (schMode == 0) {
                    NsConfusionTransposeD::CtdCopySingle<int8_t>(x, y, bytes, ubSize);
                } else if constexpr (schMode == 1) {
                    NsConfusionTransposeD::CtdCopySingle<int16_t>(x, y, bytes, ubSize);
                } else if constexpr (schMode == 2) {
                    NsConfusionTransposeD::CtdCopySingle<int32_t>(x, y, bytes, ubSize);
                } else if constexpr (schMode == 3) {
                    NsConfusionTransposeD::CtdCopySingle<int64_t>(x, y, bytes, ubSize);
                }
            }
            return;
        }
    }

    // 3) ROT 全路径裸 UB 零栈零 TPipe 直达 (InitSocState 仅一次, 零 264B 栈清零)
    if (strat == CTD_STRAT_ROT) {
        NsConfusionTransposeD::CtdRotArgs ra;
        ra.ubSize = *(__gm__ const uint64_t*)(tp + 16);
        ra.blkFactor = *(__gm__ const uint32_t*)(tp + 28);
        ra.blkTailFactor = *(__gm__ const uint32_t*)(tp + 32);
        ra.rotRows = *(__gm__ const uint32_t*)(tp + 40);
        ra.rotCols = *(__gm__ const uint32_t*)(tp + 44);
        ra.rotTileR = *(__gm__ const uint32_t*)(tp + 52);
        ra.rotTileC = *(__gm__ const uint32_t*)(tp + 56);
        ra.rotBatch = *(__gm__ const uint32_t*)(tp + 60);
        InitSocState();
        if constexpr (schMode == 0) {
            NsConfusionTransposeD::CtdRot<int8_t, 0> op;
            op.Run(x, y, ra);
        } else if constexpr (schMode == 1) {
            NsConfusionTransposeD::CtdRot<int16_t, 1> op;
            op.Run(x, y, ra);
        } else if constexpr (schMode == 2) {
            NsConfusionTransposeD::CtdRot<int32_t, 2> op;
            op.Run(x, y, ra);
        } else if constexpr (schMode == 3) {
            NsConfusionTransposeD::CtdRot<int64_t, 3> op;
            op.Run(x, y, ra);
        }
        return;
    }

    // 4) 通用大拷贝 / NLAST 兜底路径
    ConfusionTransposeDTilingData tilingData;
    tilingData.strategy = strat;
    if (strat == CTD_STRAT_NLAST) {
        tilingData.ubSize = *(__gm__ const uint64_t*)(tp + 16);
        tilingData.blkFactor = *(__gm__ const uint32_t*)(tp + 28);
        tilingData.blkTailFactor = *(__gm__ const uint32_t*)(tp + 32);
        tilingData.nlRunLen = *(__gm__ const uint32_t*)(tp + 132);
        tilingData.nlGridDims = *(__gm__ const uint32_t*)(tp + 136);
        tilingData.nlTiny = *(__gm__ const uint32_t*)(tp + 140);
        tilingData.nlElemStride = *(__gm__ const uint32_t*)(tp + 144);
        for (uint32_t i = 0; i < 8; i++) {
            tilingData.nlGridExtent[i] = *(__gm__ const uint32_t*)(tp + 148 + i * 4);
            tilingData.nlGridSrcStride[i] = *(__gm__ const uint32_t*)(tp + 180 + i * 4);
            tilingData.nlGridDstStride[i] = *(__gm__ const uint32_t*)(tp + 212 + i * 4);
        }
        TPipe pipe;
        if constexpr (schMode == 0) {
            NsConfusionTransposeD::CtdNLast<int8_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        } else if constexpr (schMode == 1) {
            NsConfusionTransposeD::CtdNLast<int16_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        } else if constexpr (schMode == 2) {
            NsConfusionTransposeD::CtdNLast<int32_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        } else if constexpr (schMode == 3) {
            NsConfusionTransposeD::CtdNLast<int64_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        }
    } else if (strat == CTD_STRAT_COPY) {
        tilingData.totalNum = *(__gm__ const uint64_t*)(tp + 8);
        tilingData.ubSize = *(__gm__ const uint64_t*)(tp + 16);
        uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        int64_t blkNum = GetBlockNum();
        uint64_t cores = (blkNum > 0) ? static_cast<uint64_t>(blkNum) : 1U;
        bool pipeNeeded = false;
        if (blockIdx < cores) {
            uint64_t base = tilingData.totalNum / cores;
            uint64_t rem = tilingData.totalNum % cores;
            uint64_t startElem = blockIdx * base + ((blockIdx < rem) ? blockIdx : rem);
            uint64_t endElem = startElem + base + ((blockIdx < rem) ? 1U : 0U);
            pipeNeeded = (endElem > startElem) &&
                         ((endElem - startElem) * (1ULL << schMode) > tilingData.ubSize / 2);
        }
        if (pipeNeeded) {
            TPipe pipe;
            if constexpr (schMode == 0) {
                NsConfusionTransposeD::CtdCopy<int8_t> op;
                op.Init(x, y, &tilingData, &pipe);
                op.Process();
            } else if constexpr (schMode == 1) {
                NsConfusionTransposeD::CtdCopy<int16_t> op;
                op.Init(x, y, &tilingData, &pipe);
                op.Process();
            } else if constexpr (schMode == 2) {
                NsConfusionTransposeD::CtdCopy<int32_t> op;
                op.Init(x, y, &tilingData, &pipe);
                op.Process();
            } else if constexpr (schMode == 3) {
                NsConfusionTransposeD::CtdCopy<int64_t> op;
                op.Init(x, y, &tilingData, &pipe);
                op.Process();
            }
        } else {
            if constexpr (schMode == 0) {
                NsConfusionTransposeD::CtdCopy<int8_t> op;
                op.Init(x, y, &tilingData, (TPipe*)nullptr);
                op.Process();
            } else if constexpr (schMode == 1) {
                NsConfusionTransposeD::CtdCopy<int16_t> op;
                op.Init(x, y, &tilingData, (TPipe*)nullptr);
                op.Process();
            } else if constexpr (schMode == 2) {
                NsConfusionTransposeD::CtdCopy<int32_t> op;
                op.Init(x, y, &tilingData, (TPipe*)nullptr);
                op.Process();
            } else if constexpr (schMode == 3) {
                NsConfusionTransposeD::CtdCopy<int64_t> op;
                op.Init(x, y, &tilingData, (TPipe*)nullptr);
                op.Process();
            }
        }
    }
}

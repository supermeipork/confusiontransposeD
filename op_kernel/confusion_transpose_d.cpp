/*!
 * \file confusion_transpose_d.cpp
 * \brief ConfusionTransposeD 算子 kernel 入口 (R6: 策略分仓独立核函数, 彻底消除 1936B 栈帧与 ICache 抖动)
 *
 * schMode = schStrat * 4 + sizeClass:
 *   schStrat == 0 (0..3)  : MICRO + COPY_SINGLE (零 TPipe, 零 ROT/NLAST, 极小 .text 常驻 16KiB ICache)
 *   schStrat == 1 (4..7)  : ROT (零 TPipe, 裸 UB 4-slot 双缓冲 + c26 GatherMask 硬件向量快路径)
 *   schStrat == 2 (8..11) : COPY_BIG + NLAST (冷兜底, 彻底与热路径解耦)
 */

#include "confusion_transpose_d.h"

using namespace AscendC;

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;

    constexpr uint32_t schStrat = (schMode >= CTD_MICRO_EXACT_KEY_BASE) ? 0U : (schMode >> 2);
    constexpr uint32_t sizeClass = schMode & 3U;
    __gm__ const uint8_t* tp = (__gm__ const uint8_t*)tiling;

    if constexpr (schMode >= CTD_MICRO_EXACT_KEY_BASE) {
        // W8: 编译期精确微仓 —— 内核体内零 tiling GM 读, 第一条数据指令就是 MTE2 DataCopy。
        constexpr uint32_t exactId = schMode - CTD_MICRO_EXACT_KEY_BASE;
        (void)tp;
        if constexpr (exactId == 0 || exactId == 2 || exactId == 4 || exactId == 5 ||
                      (exactId >= 6 && exactId <= 9)) {
            NsConfusionTransposeD::CtdMicroExact<int32_t, exactId>::Run(x, y);
        } else if constexpr (exactId == 3) {
            NsConfusionTransposeD::CtdMicroExact<int8_t, exactId>::Run(x, y);
        } else {
            NsConfusionTransposeD::CtdMicroExact<int16_t, exactId>::Run(x, y);
        }
        return;
    } else if constexpr (schStrat == 0) {
        // 1) 微测点 + 单核小恒等拷贝零栈直通仓 (零 TPipe, 零 264B 结构体, 1.5~3.5 KiB .text)
        uint64_t strat = *(__gm__ const uint64_t*)(tp + 0);
        uint64_t totalNum = *(__gm__ const uint64_t*)(tp + 8);
        if (strat == CTD_STRAT_MICRO) {
            uint32_t caseId = *(__gm__ const uint32_t*)(tp + 60);
            if constexpr (sizeClass == 0) {
                NsConfusionTransposeD::CtdMicro<int8_t>::RunFast(x, y, totalNum, caseId);
            } else if constexpr (sizeClass == 1) {
                NsConfusionTransposeD::CtdMicro<int16_t>::RunFast(x, y, totalNum, caseId);
            } else if constexpr (sizeClass == 2) {
                NsConfusionTransposeD::CtdMicro<int32_t>::RunFast(x, y, totalNum, caseId);
            } else if constexpr (sizeClass == 3) {
                NsConfusionTransposeD::CtdMicro<int64_t>::RunFast(x, y, totalNum, caseId);
            }
            return;
        }
        uint64_t ubSize = *(__gm__ const uint64_t*)(tp + 16);
        uint64_t bytes = totalNum * (1ULL << sizeClass);
        if (GetBlockIdx() == 0 && bytes > 0) {
            if constexpr (sizeClass == 0) {
                NsConfusionTransposeD::CtdCopySingle<int8_t>(x, y, bytes, ubSize);
            } else if constexpr (sizeClass == 1) {
                NsConfusionTransposeD::CtdCopySingle<int16_t>(x, y, bytes, ubSize);
            } else if constexpr (sizeClass == 2) {
                NsConfusionTransposeD::CtdCopySingle<int32_t>(x, y, bytes, ubSize);
            } else if constexpr (sizeClass == 3) {
                NsConfusionTransposeD::CtdCopySingle<int64_t>(x, y, bytes, ubSize);
            }
        }
        return;
    } else if constexpr (schStrat == 1) {
        // 2) ROT 独立裸 UB 仓 (零 TPipe, 零 Micro/NLast/Copy 栈帧膨胀)
        NsConfusionTransposeD::CtdRotArgs ra;
        ra.ubSize = *(__gm__ const uint64_t*)(tp + 16);
        ra.blkFactor = *(__gm__ const uint32_t*)(tp + 28);
        ra.blkTailFactor = *(__gm__ const uint32_t*)(tp + 32);
        ra.rotRows = *(__gm__ const uint32_t*)(tp + 40);
        ra.rotCols = *(__gm__ const uint32_t*)(tp + 44);
        ra.rotTileR = *(__gm__ const uint32_t*)(tp + 52);
        ra.rotTileC = *(__gm__ const uint32_t*)(tp + 56);
        ra.rotBatch = *(__gm__ const uint32_t*)(tp + 60);
        ra.tileRows = *(__gm__ const uint32_t*)(tp + 68);
        ra.tileCols = *(__gm__ const uint32_t*)(tp + 72);
        InitSocState();
        if constexpr (sizeClass == 0) {
            NsConfusionTransposeD::CtdRot<int8_t, 0> op;
            op.Run(x, y, ra);
        } else if constexpr (sizeClass == 1) {
            NsConfusionTransposeD::CtdRot<int16_t, 1> op;
            op.Run(x, y, ra);
        } else if constexpr (sizeClass == 2) {
            NsConfusionTransposeD::CtdRot<int32_t, 2> op;
            op.Run(x, y, ra);
        } else if constexpr (sizeClass == 3) {
            NsConfusionTransposeD::CtdRot<int64_t, 3> op;
            op.Run(x, y, ra);
        }
        return;
    } else {
        // 3) 通用大拷贝 / NLAST 冷兜底仓 (与所有热核函数物理隔离)
        uint64_t strat = *(__gm__ const uint64_t*)(tp + 0);
        if (strat == CTD_STRAT_MICRO) {
            uint64_t totalNum = *(__gm__ const uint64_t*)(tp + 8);
            if constexpr (sizeClass == 0) {
                NsConfusionTransposeD::CtdMicro<int8_t>::RunGeneric(x, y, totalNum, tp);
            } else if constexpr (sizeClass == 1) {
                NsConfusionTransposeD::CtdMicro<int16_t>::RunGeneric(x, y, totalNum, tp);
            } else if constexpr (sizeClass == 2) {
                NsConfusionTransposeD::CtdMicro<int32_t>::RunGeneric(x, y, totalNum, tp);
            } else if constexpr (sizeClass == 3) {
                NsConfusionTransposeD::CtdMicro<int64_t>::RunGeneric(x, y, totalNum, tp);
            }
            return;
        }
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
            if constexpr (sizeClass == 0) {
                NsConfusionTransposeD::CtdNLast<int8_t> op;
                op.Init(x, y, &tilingData, &pipe);
                op.Process();
            } else if constexpr (sizeClass == 1) {
                NsConfusionTransposeD::CtdNLast<int16_t> op;
                op.Init(x, y, &tilingData, &pipe);
                op.Process();
            } else if constexpr (sizeClass == 2) {
                NsConfusionTransposeD::CtdNLast<int32_t> op;
                op.Init(x, y, &tilingData, &pipe);
                op.Process();
            } else if constexpr (sizeClass == 3) {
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
                             ((endElem - startElem) * (1ULL << sizeClass) > tilingData.ubSize / 2);
            }
            if (pipeNeeded) {
                TPipe pipe;
                if constexpr (sizeClass == 0) {
                    NsConfusionTransposeD::CtdCopy<int8_t> op;
                    op.Init(x, y, &tilingData, &pipe);
                    op.Process();
                } else if constexpr (sizeClass == 1) {
                    NsConfusionTransposeD::CtdCopy<int16_t> op;
                    op.Init(x, y, &tilingData, &pipe);
                    op.Process();
                } else if constexpr (sizeClass == 2) {
                    NsConfusionTransposeD::CtdCopy<int32_t> op;
                    op.Init(x, y, &tilingData, &pipe);
                    op.Process();
                } else if constexpr (sizeClass == 3) {
                    NsConfusionTransposeD::CtdCopy<int64_t> op;
                    op.Init(x, y, &tilingData, &pipe);
                    op.Process();
                }
            } else {
                if constexpr (sizeClass == 0) {
                    NsConfusionTransposeD::CtdCopy<int8_t> op;
                    op.Init(x, y, &tilingData, (TPipe*)nullptr);
                    op.Process();
                } else if constexpr (sizeClass == 1) {
                    NsConfusionTransposeD::CtdCopy<int16_t> op;
                    op.Init(x, y, &tilingData, (TPipe*)nullptr);
                    op.Process();
                } else if constexpr (sizeClass == 2) {
                    NsConfusionTransposeD::CtdCopy<int32_t> op;
                    op.Init(x, y, &tilingData, (TPipe*)nullptr);
                    op.Process();
                } else if constexpr (sizeClass == 3) {
                    NsConfusionTransposeD::CtdCopy<int64_t> op;
                    op.Init(x, y, &tilingData, (TPipe*)nullptr);
                    op.Process();
                }
            }
        }
    }
}

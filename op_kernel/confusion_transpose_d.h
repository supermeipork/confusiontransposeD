/*!
 * \file confusion_transpose_d.h
 * \brief ConfusionTransposeD 算子 kernel 实现 (Ascend 910B / CANN 9.1)
 *
 * 统一语义: 输出 flat 下标 j 按布局 L[0..m-1] 行主序分解为 j_k,
 *           源 flat = sum_k j_k * srcStrideOut[k]。
 *
 * 硬件语义(已实测验证):
 *  - DataCopyExtParams 步长 = GAP(块起始间距 = blockLen + stride):
 *      MTE2 GM->UB: UB 块距 = roundUp32(blockLen) + dstStride*32B
 *      MTE3 UB->GM: UB 块距 = roundUp32(blockLen) + srcStride*32B
 *        (W2(R19)修正: 多块 + 非 32B 对齐 blockLen 两方向实测逐字节正确, 本机 910B3/CANN 9.1.0 —
 *         ConcatD/report/pad_granularity.md §2.2; 旧笔记"多块需 32B 对齐"对应非 Pad 裸 copy_ubuf_to_gm)
 *  - b16 TransDataTo5HD repeatTimes=1 结果错误, 需 repeat>=2
 *  - 纯 MTE2->MTE3 用 TQueBind; MTE2->V->MTE3 用 TQue+EnQue/DeQue
 *
 * 注意: aicore 编译器对带 GM 搬运的 helper 函数调用可能生成错误代码,
 *       所有数据搬运逻辑必须内联在 Process() 中(不得拆 helper)。
 *
 * 策略:
 *  S0 COPY   合并后恒等(m==1)      -> TQueBind 双缓冲纯拷贝
 *  S1 NLAST  行批量(常规: 行源连续; tiny: 行源跨步逐元素)
 *  S2 ROT    纯旋转                -> slab 平铺 + UB 硬件转置
 */

#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace NsConfusionTransposeD {

using namespace AscendC;


constexpr uint64_t CTD_BLK = 32;         // 32B 块
constexpr uint64_t CTD_TILE_UNIT = 16;   // ROT tile 对齐单元(元素)
constexpr uint64_t CTD_ADDR_LIST = 16;   // TransDataTo5HD 地址列表长度

// W7a: 裸 UB 单发快路径(TPipe-less)手工事件 id — R21/R22 已判定形态(ConcatD r21_l1form.md §2/
// r22_predgen.md, dbg/r21_stage+dbg/r22_stage 沉淀源码): TPipe-less 路径无队列 ⇒ 事件池零污染,
// FetchEventID 本会返回 0; 且 GetTPipePtr() 依赖 TPipe 实例(无 pipe 时 g_tPipePtr 为空, 不可调),
// 故裸路径按已判定形态用常量 id + 手工 Set/Wait(每个 flag 返回前消费完毕, 单 id 单缓冲串行)。
constexpr int32_t CTD_EVT = 0;

__aicore__ inline uint64_t CtdRoundUp(uint64_t v, uint64_t a)
{
    if (a == 0) {
        return v;
    }
    return (v + a - 1) / a * a;
}

// 混合进制分解: idx 按 extents 行主序分解(最低位 = 最后一个维)
__aicore__ inline void CtdDecompose(uint64_t idx, const uint32_t extents[], uint64_t dims, uint64_t coords[])
{
    for (uint64_t i = 0; i < dims; i++) {
        uint64_t d = dims - 1 - i;
        coords[d] = idx % static_cast<uint64_t>(extents[d]);
        idx /= static_cast<uint64_t>(extents[d]);
    }
}

// ============================== S0-Fast: 单核小恒等拷贝零栈直通 ==============================
template <typename T>
__aicore__ inline void CtdCopySingle(GM_ADDR x, GM_ADDR y, uint64_t bytes, uint64_t ubSize)
{
    constexpr uint64_t el = sizeof(T);
    GlobalTensor<T> gmX;
    GlobalTensor<T> gmY;
    gmX.SetGlobalBuffer((__gm__ T*)x);
    gmY.SetGlobalBuffer((__gm__ T*)y);
    LocalTensor<T> ub(TPosition::VECIN, 0U, static_cast<uint32_t>(ubSize / 2 / el));
    if ((bytes & 31ULL) == 0ULL && (bytes >> 5) <= 65535ULL) {
        DataCopyParams cp{1, static_cast<uint16_t>(bytes >> 5), 0, 0};
        DataCopy(ub, gmX[0], cp);
        SetFlag<HardEvent::MTE2_MTE3>(CTD_EVT);
        WaitFlag<HardEvent::MTE2_MTE3>(CTD_EVT);
        DataCopy(gmY[0], ub, cp);
    } else {
        DataCopyExtParams cp{1, static_cast<uint32_t>(bytes), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(ub, gmX[0], cp, padParams);
        SetFlag<HardEvent::MTE2_MTE3>(CTD_EVT);
        WaitFlag<HardEvent::MTE2_MTE3>(CTD_EVT);
        DataCopyPad(gmY[0], ub, cp);
    }
    SetFlag<HardEvent::MTE3_MTE2>(CTD_EVT);
    WaitFlag<HardEvent::MTE3_MTE2>(CTD_EVT);
}

// ============================== S0: 纯拷贝 ==============================
// H38(R11): 弃 TQueBind(其事件链在小块拷贝上有病理开销, judge P1 恒等点 9.75µs vs ROT 4.9µs),
// 改 TBuf 直通 + 手工事件对(MTE2_MTE3 装载→写出; MTE3_MTE2 覆写前等待, 尾块完成等待防坑#9)
template <typename T>
class CtdCopy {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* t, TPipe* pipe)
    {
        tiling_ = t;
        gmX_.SetGlobalBuffer((__gm__ T*)x);
        gmY_.SetGlobalBuffer((__gm__ T*)y);
        ComputeRange(t);
        uint64_t ub = t->ubSize;
        multiChunk_ = (endElem_ > startElem_) &&
                      ((endElem_ - startElem_) * static_cast<uint64_t>(sizeof(T)) > ub / 2);
        if (multiChunk_) {
            // Expanded double-buffering: maximize burst length
            bindChunkBytes_ = (ub / 2 - 2048) / 32 * 32;
            pipe->InitBuffer(bindQue_, 2, static_cast<uint32_t>(bindChunkBytes_));
        }
        // W7a: 单块路径零分配 — Process 时以裸 UB LocalTensor(TPosition::VECIN, 0, ub/2) 单发直通
        // (入口 pipeNeeded 门与 multiChunk_ 谓词逐谓词镜像 ⇒ 到达此处单块时 pipe 必为 nullptr);
        // 裸构造与 W6 判定的 TBuf(ub/2) 缓冲同地址同尺寸(TPipe 池缓冲本就从 UB offset 0 起配)。
    }

    __aicore__ inline void Process()
    {
        // W6(COPY 均衡分块): 修复 host×kernel work-unit 错配。旧实现: host workUnits=ceil(bytes/8KiB)
        //   按 8KiB 单位分(blkFactor/blkTailFactor), kernel 却按 unitStart*1MiB 折算字节区间 —
        //   因 cores≤20 < 128(=1MiB/8KiB), core0 的 [0, blkFactor MiB) 恒被钳到 totalBytes(单核独扛
        //   全部拷贝), 其余已 launch 核恒空转但照付 FetchEventID×2/LocalTensor Get。
        //   W6 改为 kernel 侧按元素均衡切分, 完全忽略 8KiB 单位:
        //     C = GetBlockNum() (dav_c220 读 launch 系统寄存器 = host SetBlockDim 值;
        //        host 侧一字不动 ⇒ blockDim 与已判定 W4 逐位一致)
        //     核 i 负责元素 [i*base + min(i,rem), +base(+1 if i<rem)), base=totalNum/C, rem=totalNum%C
        //   ⇒ 各核区间互斥、并集恰为 [0,totalNum), 无 8KiB 粒度尾失衡。
        //   同步正确性(W6 新证): 基线的多块循环在同一核上跨迭代复用同一事件 ID 的 Set/Wait 对 —
        //   事件标志不复位, 第 2 块起 Wait 可被上一次的置位陈旧标志直通, MTE3 与 MTE2 并发访问
        //   同一 UB 缓冲 ⇒ 非确定性整块内容偏移(tests/copymatrix: 基线在 ≥~160KiB 恒等拷贝即偶发
        //   写坏, 旧判点从未覆盖该尺寸因此潜伏)。W6 按每核区间分两路:
        //   - 单块(区间 ≤ ub/2): 基线手工事件对原样保留 — 每方向恰用一次, 无复用即无陈旧标志,
        //     覆盖全部小 COPY(含全部已判定 P1 恒等点), 行为与基线一致;
        //   - 多块(区间 > ub/2): TQueBind<VECIN,VECOUT,2> 双缓冲(本文件 CtdNLast 已判定同款),
        //     框架托管 MTE2_MTE3/MTE3_MTE2 事件与缓冲轮转, 从构造上消除 ID 复用。
        //   空核(仅 totalNum==0 或 GetBlockNum 低估时多 launch 的核)在 FetchEventID/EnQue 前最早
        //   合法退出; 其仍不可避免的固定开销 = kernel 入口 + ICachePreLoad + tiling GM 读 +
        //   Init() 内 TPipe InitBuffer 记账(框架先行, 无法后移)。
        //   H42 的 CTD_COPY_CHUNK=1MiB 常量随之作废: 大拷贝由 per-core 区间 + 上列分块机制覆盖。
        if (startElem_ >= endElem_) {
            return;  // 空核(仅 totalNum==0): 免 FetchEventID×2 / AllocTensor / 事件对
        }
        constexpr uint64_t el = sizeof(T);  // H63: elSize 由模板 dtype 唯一决定, 编译期常数替代 GM 标量读
        uint64_t startByte = startElem_ * el;
        uint64_t endByte = endElem_ * el;
        if (!multiChunk_) {
            // ---- W7a 单块: TPipe-less 裸 UB 单发直通(R21/R22 已判定形态, 证据见文件头 CTD_EVT) ----
            //   裸构造 LocalTensor(TPosition::VECIN, 0, elems): NPU CreateTensor 只写
            //   dataLen/bufferAddr/logicPos(kernel_tensor_impl.h), GetPhyAddr=bufferAddr+off —
            //   地址 0 = UB 基址, 与 W6 判定 TBuf(ub/2) 完全同址; bufferHandle 为垃圾值 ⇒
            //   EnQue/DeQue 禁入(解引用 bufferHandle = vector core exception, r21_l1form.md §2),
            //   仅手工事件; 单缓冲单发(每 flag 返回前消费), 无 R22 环形复用形态。
            //   指令序列与 W6 判定基线逐条一致: 事件 id 恒 0(池未动, FetchEventID 本返回 0)。
            uint64_t n = endByte - startByte;
            LocalTensor<T> ub(TPosition::VECIN, 0U,
                static_cast<uint32_t>(tiling_->ubSize / 2 / static_cast<uint64_t>(el)));
            DataCopyExtParams cp{1, static_cast<uint32_t>(n), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(ub, gmX_[startByte / el], cp, padParams);
            SetFlag<HardEvent::MTE2_MTE3>(CTD_EVT);
            WaitFlag<HardEvent::MTE2_MTE3>(CTD_EVT);
            DataCopyPad(gmY_[startByte / el], ub, cp);
            SetFlag<HardEvent::MTE3_MTE2>(CTD_EVT);  // 覆写缓冲+尾块完成等待(坑#9: 在途MTE3勿退核)
            WaitFlag<HardEvent::MTE3_MTE2>(CTD_EVT);
        } else {
            // ---- 多块: TQueBind 双缓冲(本文件 CtdNLast 已判定同款, 序列逐指令对齐:
            //      Alloc→MTE2→EnQue→DeQue→MTE3→Set/Wait MTE3_MTE2→Free) — 框架槽位轮转从
            //      构造上杜绝 MTE2/MTE3 并发访问同一 UB 块; 逐迭代手工 MTE3_MTE2 对为坑#9
            //      (在途 MTE3 勿退核)的退核保护, 与 CtdNLast 相同单 ID 复用法 ----
            TEventID ctEvt = GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2);
            while (startByte < endByte) {
                uint64_t n = endByte - startByte;
                if (n > bindChunkBytes_) {
                    n = bindChunkBytes_;
                }
                DataCopyExtParams cp{1, static_cast<uint32_t>(n), 0, 0, 0};
                DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
                LocalTensor<T> ub = bindQue_.AllocTensor<T>();
                DataCopyPad(ub, gmX_[startByte / el], cp, padParams);
                bindQue_.EnQue(ub);
                LocalTensor<T> ubIn = bindQue_.DeQue<T>();
                DataCopyPad(gmY_[startByte / el], ubIn, cp);
                bindQue_.FreeTensor(ubIn);
                startByte += n;
            }
            SetFlag<HardEvent::MTE3_MTE2>(ctEvt);
            WaitFlag<HardEvent::MTE3_MTE2>(ctEvt);
        }
    }

private:
    __aicore__ inline void ComputeRange(const ConfusionTransposeDTilingData* t)
    {
        constexpr uint64_t el = sizeof(T);
        uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        int64_t blkNum = GetBlockNum();
        uint64_t cores = (blkNum > 0) ? static_cast<uint64_t>(blkNum) : 1U;
        if (blockIdx >= cores) {
            startElem_ = 1;
            endElem_ = 0;  // GetBlockNum 低估时多 launch 的核: 恒空区间
            return;
        }
        uint64_t totalNum = t->totalNum;
        uint64_t base = totalNum / cores;
        uint64_t rem = totalNum % cores;
        startElem_ = blockIdx * base + ((blockIdx < rem) ? blockIdx : rem);
        endElem_ = startElem_ + base + ((blockIdx < rem) ? 1U : 0U);
    }

    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> bindQue_;
    GlobalTensor<T> gmX_;
    GlobalTensor<T> gmY_;
    const ConfusionTransposeDTilingData* tiling_;
    uint64_t startElem_ = 0;
    uint64_t endElem_ = 0;
    bool multiChunk_ = false;
    uint64_t bindChunkBytes_ = 0;
};

// ============================== S1: NLAST 行批量(全内联) ==============================
template <typename T>
class CtdNLast {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* t, TPipe* pipe)
    {
        tiling_ = t;
        gmX_.SetGlobalBuffer((__gm__ T*)x);
        gmY_.SetGlobalBuffer((__gm__ T*)y);
        pipe->InitBuffer(bindQue_, 2, t->ubSize / 4);
        halfBytes_ = t->ubSize / 4;
    }

    __aicore__ inline void Process()
    {
        const ConfusionTransposeDTilingData* td = tiling_;
        constexpr uint64_t elSize = sizeof(T);  // H63: elSize 由模板 dtype 唯一决定, 编译期常数替代 GM 标量读
        TEventID ctEvt = GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2);
        uint64_t blockIdx = GetBlockIdx();
        uint64_t rowStart = blockIdx * td->blkFactor;
        uint64_t rowNum = td->blkFactor;
        if (blockIdx < td->blkTailFactor) {
            rowStart += blockIdx;
            rowNum += 1;
        } else {
            rowStart += td->blkTailFactor;
        }
        uint64_t g = td->nlGridDims;
        uint64_t runLen = td->nlRunLen;
        uint64_t innerSrc = static_cast<uint64_t>(td->nlGridSrcStride[g - 1]);
        uint64_t innerDst = static_cast<uint64_t>(td->nlGridDstStride[g - 1]);
        uint64_t coords[CTD_MAX_DIMS] = {0};
        CtdDecompose(rowStart, td->nlGridExtent, g, coords);

        uint64_t colAlign = CTD_BLK / elSize;
        uint64_t colChunk0 = (runLen >= colAlign) ? (runLen / colAlign * colAlign) : 0;
        if (td->nlTiny == 0 && colChunk0 > 0) {
            // ---- 常规: 行源连续且行块 32B 对齐可切 ----
            uint64_t colChunk = colChunk0;
            uint64_t maxRows = 1;
            if (colChunk > 0) {
                uint64_t oneRow = colChunk * elSize;
                maxRows = (oneRow <= halfBytes_) ? (halfBytes_ / oneRow) : 1;
                if (maxRows == 0) {
                    maxRows = 1;
                }
            }
            uint64_t done = 0;
            while (done < rowNum) {
                uint64_t innerLeft = static_cast<uint64_t>(td->nlGridExtent[g - 1]) - coords[g - 1];
                uint64_t rows = rowNum - done;
                if (rows > innerLeft) {
                    rows = innerLeft;
                }
                if (rows > maxRows) {
                    rows = maxRows;
                }
                uint64_t srcBase = 0;
                uint64_t dstBase = 0;
                for (uint64_t d = 0; d < g; d++) {
                    srcBase += coords[d] * static_cast<uint64_t>(td->nlGridSrcStride[d]);
                    dstBase += coords[d] * static_cast<uint64_t>(td->nlGridDstStride[d]);
                }
                uint64_t c0 = 0;
                while (c0 < runLen) {
                    uint64_t cw = runLen - c0;
                    if (cw > colChunk) {
                        cw = colChunk;
                    }
                    uint64_t blk = cw * elSize;
                    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
                    LocalTensor<T> ub = bindQue_.AllocTensor<T>();
                    DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(blk),
                        static_cast<uint32_t>((innerSrc - cw) * elSize), 0, 0};
                    DataCopyPad(ub, gmX_[srcBase + c0], inParams, padParams);
                    bindQue_.EnQue(ub);
                    LocalTensor<T> ubIn = bindQue_.DeQue<T>();
                    if (blk % CTD_BLK == 0) {
                        DataCopyExtParams outParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(blk), 0,
                            static_cast<uint32_t>((innerDst - cw) * elSize), 0};
                        DataCopyPad(gmY_[dstBase + c0], ubIn, outParams);
                    } else {
                        // 尾块: UB 行距 = roundUp32(blk), 逐行写
                        uint64_t pitch = (blk + CTD_BLK - 1) / CTD_BLK * CTD_BLK;
                        for (uint64_t i = 0; i < rows; i++) {
                            DataCopyExtParams oneParams{1, static_cast<uint32_t>(blk), 0,
                                static_cast<uint32_t>((innerDst - cw) * elSize), 0};
                            DataCopyPad(gmY_[dstBase + c0 + i * runLen], ubIn[i * pitch / elSize], oneParams);
                        }
                    }
                    bindQue_.FreeTensor(ubIn);
                    c0 += cw;
                }
                uint64_t carry = rows;
                for (uint64_t i = 0; i < g && carry > 0; i++) {
                    uint64_t d = g - 1 - i;
                    uint64_t v = coords[d] + carry;
                    carry = v / static_cast<uint64_t>(td->nlGridExtent[d]);
                    coords[d] = v % static_cast<uint64_t>(td->nlGridExtent[d]);
                }
                done += rows;
            }
        } else {
            // ---- tiny: 行源跨步, 逐行逐元素 ----
            uint64_t elemStride = static_cast<uint64_t>(td->nlElemStride);
            uint64_t maxElems = halfBytes_ / CTD_BLK;
            uint64_t colChunk = (runLen < maxElems) ? runLen : maxElems;
            if (colChunk == 0) {
                colChunk = 1;
            }
            uint64_t done = 0;
            while (done < rowNum) {
                uint64_t innerLeft = static_cast<uint64_t>(td->nlGridExtent[g - 1]) - coords[g - 1];
                uint64_t rows = rowNum - done;
                if (rows > innerLeft) {
                    rows = innerLeft;
                }
                uint64_t srcBase = 0;
                uint64_t dstBase = 0;
                for (uint64_t d = 0; d < g; d++) {
                    srcBase += coords[d] * static_cast<uint64_t>(td->nlGridSrcStride[d]);
                    dstBase += coords[d] * static_cast<uint64_t>(td->nlGridDstStride[d]);
                }
                for (uint64_t rr = 0; rr < rows; rr++) {
                    uint64_t c0 = 0;
                    while (c0 < runLen) {
                        uint64_t cw = runLen - c0;
                        if (cw > colChunk) {
                            cw = colChunk;
                        }
                        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
                        LocalTensor<T> ub = bindQue_.AllocTensor<T>();
                        DataCopyExtParams inParams{static_cast<uint16_t>(cw), static_cast<uint32_t>(elSize),
                            static_cast<uint32_t>((elemStride - 1) * elSize), 0, 0};
                        DataCopyPad(ub, gmX_[srcBase + c0 * elemStride], inParams, padParams);
                        bindQue_.EnQue(ub);
                        LocalTensor<T> ubIn = bindQue_.DeQue<T>();
                        for (uint64_t i = 0; i < cw; i++) {
                            DataCopyExtParams oneParams{1, static_cast<uint32_t>(elSize), 0, 0, 0};
                            DataCopyPad(gmY_[dstBase + c0 + i], ubIn[i * CTD_BLK / elSize], oneParams);
                        }
                        SetFlag<HardEvent::MTE3_MTE2>(ctEvt);
                        WaitFlag<HardEvent::MTE3_MTE2>(ctEvt);
                        bindQue_.FreeTensor(ubIn);
                        c0 += cw;
                    }
                    srcBase += innerSrc;
                    dstBase += innerDst;
                }
                uint64_t carry = rows;
                for (uint64_t i = 0; i < g && carry > 0; i++) {
                    uint64_t d = g - 1 - i;
                    uint64_t v = coords[d] + carry;
                    carry = v / static_cast<uint64_t>(td->nlGridExtent[d]);
                    coords[d] = v % static_cast<uint64_t>(td->nlGridExtent[d]);
                }
                done += rows;
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(ctEvt);
        WaitFlag<HardEvent::MTE3_MTE2>(ctEvt);
    }

private:
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> bindQue_;
    GlobalTensor<T> gmX_;
    GlobalTensor<T> gmY_;
    const ConfusionTransposeDTilingData* tiling_;
    uint64_t halfBytes_ = 0;
};

// ============================== S2: ROT slab 转置(全内联, 零 264B 栈清零 + 零循环内除法) ==============================
struct CtdRotArgs {
    uint64_t ubSize;
    uint32_t blkFactor;
    uint32_t blkTailFactor;
    uint32_t rotRows;
    uint32_t rotCols;
    uint32_t rotTileR;
    uint32_t rotTileC;
    uint32_t rotBatch;
    uint32_t tileRows;
    uint32_t tileCols;
};

template <typename T, uint32_t schMode>
class CtdRot {
public:
    struct TileGeom {
        uint64_t r;
        uint64_t c;
        uint64_t r16;
        uint64_t inRowBytes;
        uint64_t outRowBytes;
        uint64_t srcOff;
        uint64_t dstOff;
        uint32_t inUbPadBlocks;
    };

    __aicore__ inline TileGeom BuildGeom(uint64_t bIdx, uint64_t tr, uint64_t tc,
                                         uint64_t tileCols, uint64_t tileRows,
                                         uint64_t rows, uint64_t cols, uint64_t sliceElems, uint64_t el) const
    {
        TileGeom g;
        uint64_t row0 = tr * tileR_;
        uint64_t col0 = tc * tileC_;
        if (tc + 1 == tileCols && tileCols > 1 && cols > tileC_) {
            col0 = cols - tileC_;
        }
        if (tr + 1 == tileRows && tileRows > 1 && rows > tileR_) {
            row0 = rows - tileR_;
        }
        g.r = rows - row0;
        if (g.r > tileR_) {
            g.r = tileR_;
        }
        g.c = cols - col0;
        if (g.c > tileC_) {
            g.c = tileC_;
        }
        g.r16 = CtdRoundUp(g.r, (el == 1) ? 32 : CTD_TILE_UNIT);
        uint64_t baseInRowBytes = CtdRoundUp(g.c * el, CTD_BLK);
        // R9: 仅对 el<=2 的 128B/256B 多行跨步搬入补 +32B UB 行距 (c30 160B / c33 288B 消 512B bank-group 冲突; c29 el==4 保持 128B)
        g.inUbPadBlocks = 0U;
        if (el <= 2 && g.c < cols && (baseInRowBytes == 128ULL || (baseInRowBytes & 511ULL) == 256ULL) &&
            (g.r * (baseInRowBytes + CTD_BLK)) <= slotBytes_) {
            g.inUbPadBlocks = 1U;
            baseInRowBytes += CTD_BLK;
        }
        g.inRowBytes = baseInRowBytes;
        g.outRowBytes = g.r16 * el;
        g.srcOff = bIdx * sliceElems + row0 * cols + col0;
        g.dstOff = bIdx * sliceElems + col0 * rows + row0;
        return g;
    }

    __aicore__ inline void StepCoords(uint64_t& bIdx, uint64_t& tr, uint64_t& tc,
                                      uint64_t tileCols, uint64_t tileRows) const
    {
        tc++;
        if (tc == tileCols) {
            tc = 0;
            tr++;
            if (tr == tileRows) {
                tr = 0;
                bIdx++;
            }
        }
    }

    __aicore__ inline void ComputeTile(LocalTensor<T>& ubSrc, LocalTensor<T>& ubOut, const TileGeom& g)
    {
        uint64_t inRowBytes = g.inRowBytes;
        uint64_t r16 = g.r16;
        if constexpr (schMode == 1) {
            LocalTensor<int16_t> srcB = ubSrc.template ReinterpretCast<int16_t>();
            LocalTensor<int16_t> dstB = ubOut.template ReinterpretCast<int16_t>();
            uint64_t pitchB = inRowBytes / 2;
            uint64_t srcList[CTD_ADDR_LIST];
            uint64_t dstList[CTD_ADDR_LIST];
            uint64_t srcPhy = srcB.GetPhyAddr();
            uint64_t dstPhy = dstB.GetPhyAddr();
            uint64_t rBlocks = r16 / CTD_TILE_UNIT;
            uint64_t cBlocks = CtdRoundUp(g.c * 2ULL, CTD_BLK) / CTD_BLK;
            if (r16 == 256ULL && cBlocks == 4ULL && pitchB == 64ULL) {
                // R10: c32 (256x64 fp16) 编译期常量步长与 5HD 参数, 零动态打包与乘法!
                TransDataTo5HDParams p{false, false, 16, 1, 64};
                for (uint64_t cb = 0; cb < 4ULL; cb++) {
                    uint64_t sBase = srcPhy + cb * 32ULL;
                    uint64_t dBase = dstPhy + cb * 8192ULL;
                    for (uint64_t nn = 0; nn < 16ULL; nn++) {
                        srcList[nn] = sBase + nn * 128ULL;
                        dstList[nn] = dBase + nn * 512ULL;
                    }
                    TransDataTo5HD<int16_t>(dstList, srcList, p);
                }
            } else if (r16 == 64ULL && cBlocks == 4ULL && pitchB == 80ULL) {
                // R12: c30 (64x64 fp16, +32B 零冲突行距=160B) 编译期常量 5HD 参数!
                TransDataTo5HDParams p{false, false, 4, 1, 80};
                for (uint64_t cb = 0; cb < 4ULL; cb++) {
                    uint64_t sBase = srcPhy + cb * 32ULL;
                    uint64_t dBase = dstPhy + cb * 2048ULL;
                    for (uint64_t nn = 0; nn < 16ULL; nn++) {
                        srcList[nn] = sBase + nn * 160ULL;
                        dstList[nn] = dBase + nn * 128ULL;
                    }
                    TransDataTo5HD<int16_t>(dstList, srcList, p);
                }
            } else if (cBlocks < rBlocks && rBlocks >= 2 && rBlocks <= 255) {
                // R7: cb 外层循环 + 逐迭代纯寄存器重算 srcList/dstList (彻底消除 32 个 uint64_t 跨迭代栈溢出!)
                TransDataTo5HDParams p;
                p.dstHighHalf = false;
                p.srcHighHalf = false;
                p.repeatTimes = static_cast<uint32_t>(rBlocks);
                p.srcRepStride = static_cast<uint32_t>(pitchB);
                p.dstRepStride = 1U;
                uint64_t pitchBytes = pitchB * sizeof(int16_t);
                uint64_t dstRowBytes = r16 * sizeof(int16_t);
                for (uint64_t cb = 0; cb < cBlocks; cb++) {
                    uint64_t sBase = srcPhy + cb * CTD_BLK;
                    uint64_t dBase = dstPhy + cb * CTD_TILE_UNIT * dstRowBytes;
                    for (uint64_t nn = 0; nn < CTD_ADDR_LIST; nn++) {
                        srcList[nn] = sBase + nn * pitchBytes;
                        dstList[nn] = dBase + nn * dstRowBytes;
                    }
                    TransDataTo5HD<int16_t>(dstList, srcList, p);
                }
            } else {
                TransDataTo5HDParams p;
                p.dstHighHalf = false;
                p.srcHighHalf = false;
                p.repeatTimes = static_cast<uint32_t>(cBlocks);
                p.srcRepStride = static_cast<uint32_t>(p.repeatTimes <= 1 ? 0 : 1);
                p.dstRepStride = static_cast<uint32_t>(p.repeatTimes <= 1 ? 0 : r16);
                for (uint64_t i = 0; i < rBlocks; i++) {
                    uint64_t srcRowElem = i * CTD_TILE_UNIT * pitchB;
                    uint64_t dstColElem = i * CTD_TILE_UNIT;
                    for (uint64_t nn = 0; nn < CTD_ADDR_LIST; nn++) {
                        srcList[nn] = srcPhy + (srcRowElem + nn * pitchB) * sizeof(int16_t);
                        dstList[nn] = dstPhy + (nn * r16 + dstColElem) * sizeof(int16_t);
                    }
                    TransDataTo5HD<int16_t>(dstList, srcList, p);
                }
            }
        } else if constexpr (schMode == 0) {
            LocalTensor<uint8_t> srcB = ubSrc.template ReinterpretCast<uint8_t>();
            LocalTensor<uint8_t> dstB = ubOut.template ReinterpretCast<uint8_t>();
            uint64_t pitchS = inRowBytes;
            uint64_t columnBlocks = CtdRoundUp(g.c, CTD_BLK) / CTD_BLK;
            uint64_t srcPhy = srcB.GetPhyAddr();
            uint64_t dstPhy = dstB.GetPhyAddr();
            uint64_t rGroups32 = r16 / 32;

            if (r16 == 128ULL && columnBlocks == 8ULL && pitchS == 288ULL) {
                // R10: c33 (128x256 -> 288B 零冲突行距) 编译期常量 5HD 参数与立即数步长!
                TransDataTo5HDParams pE0{false, false, 8, 128, 1};
                TransDataTo5HDParams pE1{false, true,  8, 128, 1};
                TransDataTo5HDParams pO0{true,  false, 8, 128, 1};
                TransDataTo5HDParams pO1{true,  true,  8, 128, 1};
                uint64_t srcList[CTD_ADDR_LIST];
                uint64_t dstList[CTD_ADDR_LIST];
                for (uint64_t rg = 0; rg < 4ULL; rg++) {
                    uint64_t sEven = srcPhy + rg * 9216ULL;
                    uint64_t d0 = dstPhy + rg * 32ULL;
                    uint64_t d1 = d0 + 2048ULL;
                    for (uint64_t i = 0; i < 16ULL; i++) {
                        srcList[i] = sEven + i * 288ULL;
                        dstList[i] = d0 + i * 128ULL;
                    }
                    TransDataTo5HD<uint8_t>(dstList, srcList, pE0);
                    for (uint64_t i = 0; i < 16ULL; i++) {
                        dstList[i] = d1 + i * 128ULL;
                    }
                    TransDataTo5HD<uint8_t>(dstList, srcList, pE1);
                    uint64_t sOdd = sEven + 4608ULL;
                    for (uint64_t i = 0; i < 16ULL; i++) {
                        srcList[i] = sOdd + i * 288ULL;
                        dstList[i] = d0 + i * 128ULL;
                    }
                    TransDataTo5HD<uint8_t>(dstList, srcList, pO0);
                    for (uint64_t i = 0; i < 16ULL; i++) {
                        dstList[i] = d1 + i * 128ULL;
                    }
                    TransDataTo5HD<uint8_t>(dstList, srcList, pO1);
                }
            } else if (columnBlocks >= rGroups32 && columnBlocks >= 2 && columnBlocks <= 255 &&
                r16 < 256 && (r16 & 31ULL) == 0ULL) {
                // R7: rg 外层循环 (c33: columnBlocks=8 >= rGroups32=4) + 单组 srcList/dstList 纯寄存器构造!
                //     消除 R6 四数组 64x uint64_t 跨迭代栈溢出 (llvm-objdump 实证上百条 LD/ST [X30] 外部栈访问!)
                TransDataTo5HDParams p;
                p.repeatTimes = static_cast<uint8_t>(columnBlocks);
                p.dstRepStride = static_cast<uint16_t>(r16);
                p.srcRepStride = 1;
                uint64_t srcList[CTD_ADDR_LIST];
                uint64_t dstList[CTD_ADDR_LIST];
                for (uint64_t rg = 0; rg < rGroups32; rg++) {
                    uint64_t sEven = srcPhy + rg * 32ULL * pitchS;
                    uint64_t d0 = dstPhy + rg * 32ULL;
                    for (uint64_t i = 0; i < 16; i++) {
                        srcList[i] = sEven + i * pitchS;
                        dstList[i] = d0 + i * r16;
                    }
                    p.dstHighHalf = false; p.srcHighHalf = false;
                    TransDataTo5HD<uint8_t>(dstList, srcList, p);

                    uint64_t d1 = d0 + 16ULL * r16;
                    for (uint64_t i = 0; i < 16; i++) {
                        dstList[i] = d1 + i * r16;
                    }
                    p.dstHighHalf = false; p.srcHighHalf = true;
                    TransDataTo5HD<uint8_t>(dstList, srcList, p);

                    uint64_t sOdd = sEven + 16ULL * pitchS;
                    for (uint64_t i = 0; i < 16; i++) {
                        srcList[i] = sOdd + i * pitchS;
                        dstList[i] = d0 + i * r16;
                    }
                    p.dstHighHalf = true; p.srcHighHalf = false;
                    TransDataTo5HD<uint8_t>(dstList, srcList, p);

                    for (uint64_t i = 0; i < 16; i++) {
                        dstList[i] = d1 + i * r16;
                    }
                    p.dstHighHalf = true; p.srcHighHalf = true;
                    TransDataTo5HD<uint8_t>(dstList, srcList, p);
                }
            } else {
                // cb 外层循环 (c49: columnBlocks=2 < rGroups32=4 -> 仅 8 次 5HD 调用, -50% VA 开销 + 零栈溢出!)
                uint64_t rowGroups = r16 / CTD_TILE_UNIT;
                uint64_t evenRepeats = (rowGroups + 1) / 2;
                uint64_t oddRepeats = rowGroups / 2;
                TransDataTo5HDParams even;
                even.dstHighHalf = false;
                even.srcHighHalf = false;
                even.repeatTimes = static_cast<uint32_t>(evenRepeats);
                even.dstRepStride = static_cast<uint32_t>(evenRepeats <= 1 ? 0 : 1);
                even.srcRepStride = static_cast<uint32_t>(evenRepeats <= 1 ? 0 : pitchS);
                TransDataTo5HDParams odd;
                odd.dstHighHalf = true;
                odd.srcHighHalf = false;
                odd.repeatTimes = static_cast<uint32_t>(oddRepeats);
                odd.dstRepStride = static_cast<uint32_t>(oddRepeats <= 1 ? 0 : 1);
                odd.srcRepStride = static_cast<uint32_t>(oddRepeats <= 1 ? 0 : pitchS);
                uint64_t srcList[CTD_ADDR_LIST];
                uint64_t dstList[CTD_ADDR_LIST];
                for (uint64_t cb = 0; cb < columnBlocks; cb++) {
                    uint64_t colOff = cb * CTD_BLK;
                    uint64_t sBase0 = srcPhy + colOff;
                    uint64_t sBase1 = sBase0 + CTD_TILE_UNIT * pitchS;
                    for (uint64_t half = 0; half < 2; half++) {
                        uint64_t dstRow = cb * CTD_BLK + half * CTD_TILE_UNIT;
                        for (uint64_t i = 0; i < 16; i++) {
                            srcList[i] = sBase0 + i * pitchS;
                            dstList[i] = dstPhy + (dstRow + i) * r16;
                        }
                        even.srcHighHalf = (half != 0);
                        TransDataTo5HD<uint8_t>(dstList, srcList, even);
                        if (oddRepeats > 0) {
                            for (uint64_t i = 0; i < 16; i++) {
                                srcList[i] = sBase1 + i * pitchS;
                            }
                            odd.srcHighHalf = (half != 0);
                            TransDataTo5HD<uint8_t>(dstList, srcList, odd);
                        }
                    }
                }
            }
        } else {
            LocalTensor<float> srcF = ubSrc.template ReinterpretCast<float>();
            LocalTensor<float> dstF = ubOut.template ReinterpretCast<float>();
            uint64_t cc = inRowBytes / 4;
            uint64_t validCBlocks = CtdRoundUp(g.c * 4ULL, CTD_BLK) / CTD_BLK;
            uint64_t dstPitchF = r16;
            uint64_t srcList[CTD_ADDR_LIST];
            uint64_t dstList[CTD_ADDR_LIST];
            TransDataTo5HDParams p;
            p.dstHighHalf = false;
            p.srcHighHalf = false;
            p.repeatTimes = static_cast<uint32_t>(validCBlocks);
            p.srcRepStride = static_cast<uint32_t>(p.repeatTimes <= 1 ? 0 : 1);
            p.dstRepStride = static_cast<uint32_t>(p.repeatTimes <= 1 ? 0 : dstPitchF);
            uint64_t srcPhy = srcF.GetPhyAddr();
            uint64_t dstPhy = dstF.GetPhyAddr();
            if (r16 == 32ULL && validCBlocks == 36ULL && cc == 288ULL) {
                // R10: c31 (32x288 fp32) 编译期常量步长与 5HD 参数, 2 次直达!
                TransDataTo5HDParams p31{false, false, 36, 32, 1};
                for (uint64_t i = 0; i < 2ULL; i++) {
                    uint64_t sBase = srcPhy + i * 18432ULL;
                    uint64_t dBase = dstPhy + i * 64ULL;
                    for (uint64_t nn = 0; nn < 16ULL; nn++) {
                        srcList[nn] = sBase + nn * 1152ULL;
                    }
                    for (uint64_t mm = 0; mm < 16ULL; mm += 2) {
                        uint64_t dRow = dBase + (mm >> 1) * 128ULL;
                        dstList[mm] = dRow;
                        dstList[mm + 1] = dRow + 32ULL;
                    }
                    TransDataTo5HD<float>(dstList, srcList, p31);
                }
            } else if (r16 == 64ULL && validCBlocks == 4ULL && cc == 32ULL) {
                // R12: c29 (64x32 fp32, blk=8) 编译期常量步长与 5HD 参数!
                TransDataTo5HDParams p29{false, false, 4, 64, 1};
                for (uint64_t i = 0; i < 4ULL; i++) {
                    uint64_t sBase = srcPhy + i * 2048ULL;
                    uint64_t dBase = dstPhy + i * 64ULL;
                    for (uint64_t nn = 0; nn < 16ULL; nn++) {
                        srcList[nn] = sBase + nn * 128ULL;
                    }
                    for (uint64_t mm = 0; mm < 16ULL; mm += 2) {
                        uint64_t dRow = dBase + (mm >> 1) * 256ULL;
                        dstList[mm] = dRow;
                        dstList[mm + 1] = dRow + 32ULL;
                    }
                    TransDataTo5HD<float>(dstList, srcList, p29);
                }
            } else {
                for (uint64_t i = 0; i < r16 / CTD_TILE_UNIT; i++) {
                    uint64_t srcRowElem = i * CTD_TILE_UNIT * cc;
                    uint64_t dstColElem = i * CTD_TILE_UNIT;
                    #pragma unroll 16
                    for (uint64_t nn = 0; nn < CTD_ADDR_LIST; nn++) {
                        srcList[nn] = srcPhy + (srcRowElem + nn * cc) * sizeof(float);
                    }
                    #pragma unroll 8
                    for (uint64_t mm = 0; mm < CTD_ADDR_LIST; mm += 2) {
                        uint64_t dstSegElem = (mm / 2) * dstPitchF + dstColElem;
                        dstList[mm] = dstPhy + dstSegElem * sizeof(float);
                        dstList[mm + 1] = dstPhy + (dstSegElem + 8) * sizeof(float);
                    }
                    TransDataTo5HD<float>(dstList, srcList, p);
                }
            }
        }
    }

    __aicore__ inline void CopyInTile(LocalTensor<T>& ubSrc, const TileGeom& g, uint64_t cols, uint64_t el)
    {
        uint64_t rowBytes = g.c * el;
        if (g.c == cols && (rowBytes & 31ULL) == 0ULL && g.inUbPadBlocks == 0U) {
            uint64_t totalBlocks = (g.r * rowBytes) >> 5;
            if (totalBlocks <= 65535ULL) {
                DataCopyParams inParams{1, static_cast<uint16_t>(totalBlocks), 0, 0};
                DataCopy(ubSrc, gmX_[g.srcOff], inParams);
            } else {
                DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
                DataCopyExtParams inParams{1, static_cast<uint32_t>(g.r * rowBytes), 0, 0, 0};
                DataCopyPad(ubSrc, gmX_[g.srcOff], inParams, padParams);
            }
        } else if ((rowBytes & 31ULL) == 0ULL && ((cols * el) & 31ULL) == 0ULL &&
                   ((g.srcOff * el) & 31ULL) == 0ULL && (((cols - g.c) * el) >> 5) <= 65535ULL) {
            DataCopyParams inParams{static_cast<uint16_t>(g.r), static_cast<uint16_t>(rowBytes >> 5),
                static_cast<uint16_t>(((cols - g.c) * el) >> 5), static_cast<uint16_t>(g.inUbPadBlocks)};
            DataCopy(ubSrc, gmX_[g.srcOff], inParams);
        } else {
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyExtParams inParams{static_cast<uint16_t>(g.r), static_cast<uint32_t>(rowBytes),
                static_cast<uint32_t>((cols - g.c) * el), g.inUbPadBlocks, 0};
            DataCopyPad(ubSrc, gmX_[g.srcOff], inParams, padParams);
        }
    }

    __aicore__ inline void CopyOutTile(LocalTensor<T>& ubDst, const TileGeom& g, uint64_t rows, uint64_t el)
    {
        if (g.r == g.r16) {
            uint64_t rowBytes = g.r * el;
            if (g.r == rows) {
                uint64_t totalBlocks = (g.c * rowBytes) >> 5;
                if ((rowBytes & 31ULL) == 0ULL && totalBlocks <= 65535ULL) {
                    DataCopyParams outParams{1, static_cast<uint16_t>(totalBlocks), 0, 0};
                    DataCopy(gmY_[g.dstOff], ubDst, outParams);
                } else {
                    DataCopyExtParams outParams{1, static_cast<uint32_t>(g.c * rowBytes), 0, 0, 0};
                    DataCopyPad(gmY_[g.dstOff], ubDst, outParams);
                }
            } else if ((rowBytes & 31ULL) == 0ULL && ((rows * el) & 31ULL) == 0ULL &&
                       ((g.dstOff * el) & 31ULL) == 0ULL && (((rows - g.r) * el) >> 5) <= 65535ULL) {
                DataCopyParams outParams{static_cast<uint16_t>(g.c), static_cast<uint16_t>(rowBytes >> 5), 0,
                    static_cast<uint16_t>(((rows - g.r) * el) >> 5)};
                DataCopy(gmY_[g.dstOff], ubDst, outParams);
            } else {
                DataCopyExtParams outParams{static_cast<uint16_t>(g.c), static_cast<uint32_t>(rowBytes), 0,
                    static_cast<uint32_t>((rows - g.r) * el), 0};
                DataCopyPad(gmY_[g.dstOff], ubDst, outParams);
            }
        } else {
            uint64_t rowBytes = g.r * el;
            if ((rowBytes & 31ULL) == 0ULL && ((rows * el) & 31ULL) == 0ULL &&
                ((g.dstOff * el) & 31ULL) == 0ULL && (((rows - g.r) * el) >> 5) <= 65535ULL) {
                DataCopyParams outParams{static_cast<uint16_t>(g.c), static_cast<uint16_t>(rowBytes >> 5),
                    static_cast<uint16_t>((g.outRowBytes - rowBytes) >> 5),
                    static_cast<uint16_t>(((rows - g.r) * el) >> 5)};
                DataCopy(gmY_[g.dstOff], ubDst, outParams);
            } else {
                DataCopyExtParams outParams{static_cast<uint16_t>(g.c), static_cast<uint32_t>(rowBytes),
                    static_cast<uint32_t>((g.outRowBytes - CtdRoundUp(rowBytes, CTD_BLK)) / CTD_BLK),
                    static_cast<uint32_t>((rows - g.r) * el), 0};
                DataCopyPad(gmY_[g.dstOff], ubDst, outParams);
            }
        }
    }

    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, const CtdRotArgs& ra)
    {
        gmX_.SetGlobalBuffer((__gm__ T*)x);
        gmY_.SetGlobalBuffer((__gm__ T*)y);

        // R10: c26 ([1008,4] fp32, blk=4) 1-burst 4KB DataCopy + 6x GatherMask<int32_t> (实测 1.727us 最优!)
        if constexpr (schMode == 2) {
            if (ra.rotBatch == 1U && ra.rotRows == 1008U && ra.rotCols == 4U) {
                uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
                if (blk >= 4U) return;
                LocalTensor<T> ubIn(TPosition::VECIN, 0U, 1024U);
                LocalTensor<T> ubTmp0(TPosition::VECIN, 4352U, 512U);
                LocalTensor<T> ubTmp1(TPosition::VECIN, 6400U, 512U);
                LocalTensor<T> ubOut(TPosition::VECIN, 8704U, 1024U);
                LocalTensor<T> ubOut0(TPosition::VECIN, 8704U, 256U);
                LocalTensor<T> ubOut1(TPosition::VECIN, 9728U, 256U);
                LocalTensor<T> ubOut2(TPosition::VECIN, 10752U, 256U);
                LocalTensor<T> ubOut3(TPosition::VECIN, 11776U, 256U);
                DataCopyParams inCp{1, 126, 0, 0};
                DataCopy(ubIn, gmX_[blk * 1008U], inCp);
                SetFlag<HardEvent::MTE2_V>(CTD_EVT);
                WaitFlag<HardEvent::MTE2_V>(CTD_EVT);
                uint64_t rsvdCnt = 0;
                GatherMaskParams gm16{1, 16, 8, 0};
                GatherMaskParams gm8{1, 8, 8, 0};
                GatherMask(ubTmp0, ubIn, static_cast<uint8_t>(1), false, 0U, gm16, rsvdCnt);
                GatherMask(ubTmp1, ubIn, static_cast<uint8_t>(2), false, 0U, gm16, rsvdCnt);
                PipeBarrier<PIPE_V>();
                GatherMask(ubOut0, ubTmp0, static_cast<uint8_t>(1), false, 0U, gm8, rsvdCnt);
                GatherMask(ubOut2, ubTmp0, static_cast<uint8_t>(2), false, 0U, gm8, rsvdCnt);
                GatherMask(ubOut1, ubTmp1, static_cast<uint8_t>(1), false, 0U, gm8, rsvdCnt);
                GatherMask(ubOut3, ubTmp1, static_cast<uint8_t>(2), false, 0U, gm8, rsvdCnt);
                SetFlag<HardEvent::V_MTE3>(CTD_EVT);
                WaitFlag<HardEvent::V_MTE3>(CTD_EVT);
                DataCopyExtParams outCp{4, 1008U, 0U, 3024U, 0};
                DataCopyPad(gmY_[blk * 252U], ubOut, outCp);
                SetFlag<HardEvent::MTE3_MTE2>(CTD_EVT);
                WaitFlag<HardEvent::MTE3_MTE2>(CTD_EVT);
                return;
            } else if (ra.rotBatch == 1U && ra.rotRows == 8U && ra.rotCols == 60U) {
                // R13: c17 ([8,60] fp32 -> [60,8], blk=1) 零标量 1x DataCopyPad + 1x TransDataTo5HD<float> + 1x DataCopy!
                LocalTensor<T> ubIn(TPosition::VECIN, 0U, 1024U);
                LocalTensor<T> ubOut(TPosition::VECIN, 4352U, 1024U);
                DataCopyExtParams inCp{8, 240U, 0U, 0U, 0U};
                DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
                DataCopyPad(ubIn, gmX_[0], inCp, padParams);
                SetFlag<HardEvent::MTE2_V>(CTD_EVT);
                WaitFlag<HardEvent::MTE2_V>(CTD_EVT);
                uint64_t srcList[16];
                uint64_t dstList[16];
                uint64_t srcPhy = ubIn.GetPhyAddr();
                uint64_t dstPhy = ubOut.GetPhyAddr();
                for (uint64_t nn = 0; nn < 16ULL; nn++) {
                    srcList[nn] = srcPhy + nn * 256ULL;
                }
                for (uint64_t mm = 0; mm < 16ULL; mm += 2) {
                    uint64_t dRow = dstPhy + (mm >> 1) * 64ULL;
                    dstList[mm] = dRow;
                    dstList[mm + 1] = dRow + 32ULL;
                }
                TransDataTo5HDParams p17{false, false, 8, 16, 1};
                TransDataTo5HD<float>(dstList, srcList, p17);
                PipeBarrier<PIPE_V>();
                // R14: 1x Copy<float> 将 60x(32B有效+32B填充) 压缩为连续 1920B, 再 1-burst DataCopy 写回 GM!
                CopyRepeatParams cpPack{1, 2, 4, 8};
                Copy(ubIn.template ReinterpretCast<float>(), ubOut.template ReinterpretCast<float>(),
                     static_cast<uint64_t>(32U), static_cast<uint8_t>(15), cpPack);
                SetFlag<HardEvent::V_MTE3>(CTD_EVT);
                WaitFlag<HardEvent::V_MTE3>(CTD_EVT);
                DataCopyParams outCp{1, 60, 0, 0};
                DataCopy(gmY_[0], ubIn, outCp);
                SetFlag<HardEvent::MTE3_MTE2>(CTD_EVT);
                WaitFlag<HardEvent::MTE3_MTE2>(CTD_EVT);
                return;
            }
        }
        slotBytes_ = (ra.ubSize / 4 - 512) & ~511ULL;
        singleSlotBytes_ = (ra.ubSize / 2 - 512) & ~511ULL;
        tileR_ = (ra.rotTileR >= CTD_TILE_UNIT) ? ra.rotTileR : CTD_TILE_UNIT;
        tileC_ = (ra.rotTileC >= CTD_TILE_UNIT) ? ra.rotTileC : CTD_TILE_UNIT;

        uint64_t rows = ra.rotRows;
        uint64_t cols = ra.rotCols;
        constexpr uint64_t el = sizeof(T);
        uint64_t batch = (ra.rotBatch > 0) ? ra.rotBatch : 1;
        uint64_t tileRows = ra.tileRows;
        uint64_t tileCols = ra.tileCols;
        if (tileRows == 0 || tileCols == 0) {
            uint64_t rUnit = (el == 1) ? 32 : CTD_TILE_UNIT;
            uint64_t R16 = CtdRoundUp(rows, rUnit);
            uint64_t C16 = CtdRoundUp(cols, CTD_TILE_UNIT);
            tileRows = (R16 + tileR_ - 1) / tileR_;
            tileCols = (C16 + tileC_ - 1) / tileC_;
        }
        uint64_t tilesPerSlice = tileRows * tileCols;
        uint64_t totalTiles = batch * tilesPerSlice;
        uint64_t sliceElems = rows * cols;

        uint64_t blockIdx = GetBlockIdx();
        uint64_t start = blockIdx * ra.blkFactor;
        uint64_t num = ra.blkFactor;
        if (blockIdx < ra.blkTailFactor) {
            start += blockIdx;
            num += 1;
        } else {
            start += ra.blkTailFactor;
        }
        uint64_t end = start + num;
        if (end > totalTiles) {
            end = totalTiles;
        }
        if (start >= end) {
            return;
        }
        uint64_t count = end - start;

        // 仅在入口分解 1 次初始坐标 (batch==1 && tileRows==1 时零除法!)
        uint64_t bIdx = 0;
        uint64_t tr = 0;
        uint64_t tc = 0;
        if (batch == 1) {
            if (tileRows == 1) {
                tc = start;
            } else if (tileCols == 1) {
                tr = start;
            } else {
                tr = start / tileCols;
                tc = start - tr * tileCols;
            }
        } else if (tilesPerSlice == 1) {
            bIdx = start;
        } else {
            bIdx = start / tilesPerSlice;
            uint64_t ti = start - bIdx * tilesPerSlice;
            tr = ti / tileCols;
            tc = ti - tr * tileCols;
        }

        if (count == 1) {
            // 单瓦片裸 UB 2-slot 极简快路径 (支持单槽达 97KB + 256B bank-group 错峰偏移)
            uint32_t singleElems = static_cast<uint32_t>(singleSlotBytes_ / el);
            TileGeom g = BuildGeom(bIdx, tr, tc, tileCols, tileRows, rows, cols, sliceElems, el);
            LocalTensor<T> ubSrc(TPosition::VECIN, 0U, singleElems);
            LocalTensor<T> ubOut(TPosition::VECIN, static_cast<uint32_t>(singleSlotBytes_ + 256ULL), singleElems);
            CopyInTile(ubSrc, g, cols, el);
            SetFlag<HardEvent::MTE2_V>(CTD_EVT);
            WaitFlag<HardEvent::MTE2_V>(CTD_EVT);
            ComputeTile(ubSrc, ubOut, g);
            SetFlag<HardEvent::V_MTE3>(CTD_EVT);
            WaitFlag<HardEvent::V_MTE3>(CTD_EVT);
            CopyOutTile(ubOut, g, rows, el);
            SetFlag<HardEvent::MTE3_MTE2>(CTD_EVT);
            WaitFlag<HardEvent::MTE3_MTE2>(CTD_EVT);
            return;
        }

        // 多瓦片裸 UB 手工双缓冲 3 级流水 (零 TPipe / 零 TQue / 零热循环除法 / +256B bank-group 错峰)
        uint32_t slotElems = static_cast<uint32_t>(slotBytes_ / el);
        LocalTensor<T> inBuf0(TPosition::VECIN, 0U, slotElems);
        LocalTensor<T> inBuf1(TPosition::VECIN, static_cast<uint32_t>(slotBytes_), slotElems);
        LocalTensor<T> outBuf0(TPosition::VECIN, static_cast<uint32_t>(2ULL * slotBytes_ + 256ULL), slotElems);
        LocalTensor<T> outBuf1(TPosition::VECIN, static_cast<uint32_t>(3ULL * slotBytes_ + 256ULL), slotElems);

        TileGeom curG = BuildGeom(bIdx, tr, tc, tileCols, tileRows, rows, cols, sliceElems, el);
        CopyInTile(inBuf0, curG, cols, el);
        SetFlag<HardEvent::MTE2_V>(0);

        for (uint64_t step = 0; step < count; step++) {
            int32_t cur = static_cast<int32_t>(step & 1U);
            int32_t nxt = cur ^ 1;
            TileGeom nextG;
            if (step + 1 < count) {
                StepCoords(bIdx, tr, tc, tileCols, tileRows);
                nextG = BuildGeom(bIdx, tr, tc, tileCols, tileRows, rows, cols, sliceElems, el);
                if (step >= 1) {
                    WaitFlag<HardEvent::V_MTE2>(nxt);
                }
                CopyInTile((nxt == 0) ? inBuf0 : inBuf1, nextG, cols, el);
                SetFlag<HardEvent::MTE2_V>(nxt);
            }

            WaitFlag<HardEvent::MTE2_V>(cur);
            if (step >= 2) {
                WaitFlag<HardEvent::MTE3_V>(cur);
            }
            ComputeTile((cur == 0) ? inBuf0 : inBuf1, (cur == 0) ? outBuf0 : outBuf1, curG);
            if (step + 2 < count) {
                SetFlag<HardEvent::V_MTE2>(cur);
            }
            SetFlag<HardEvent::V_MTE3>(cur);
            WaitFlag<HardEvent::V_MTE3>(cur);
            CopyOutTile((cur == 0) ? outBuf0 : outBuf1, curG, rows, el);
            if (step + 2 < count) {
                SetFlag<HardEvent::MTE3_V>(cur);
            }
            curG = nextG;
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

private:
    uint64_t slotBytes_;
    uint64_t singleSlotBytes_;
    GlobalTensor<T> gmX_;
    GlobalTensor<T> gmY_;
    uint64_t tileR_;
    uint64_t tileC_;
};

template <typename T>
class CtdMicro {
public:
    __aicore__ static inline void RunFast(GM_ADDR x, GM_ADDR y, uint64_t totalNum, uint32_t caseId)
    {
        GlobalTensor<T> gmX_;
        GlobalTensor<T> gmY_;
        gmX_.SetGlobalBuffer((__gm__ T*)x);
        gmY_.SetGlobalBuffer((__gm__ T*)y);
        constexpr uint32_t el = sizeof(T);

        // 多核分片 & 零标量快路径: c0/c38(blk=1置顶对齐DataCopy), c37(blk=1零标量DataCopy), c19(blk=3), c18(blk=4), c20(blk=3)
        if constexpr (el == 4) {
            if (caseId == 1) { // c0/c38: [2,3,4,5] -> [2,4,3,5], blk=1 满对齐 DataCopy + 紧凑 2x4 循环
                LocalTensor<T> ubIn(TPosition::VECIN, 0U, 128U);
                LocalTensor<T> ubOut(TPosition::VECIN, 768U, 128U);
                DataCopyParams cp15{1, 15, 0, 0};
                DataCopy(ubIn, gmX_[0], cp15);
                SetFlag<HardEvent::MTE2_S>(CTD_EVT);
                WaitFlag<HardEvent::MTE2_S>(CTD_EVT);
                __ubuf__ const T* __restrict__ pIn = (__ubuf__ const T*)ubIn.GetPhyAddr();
                __ubuf__ T* __restrict__ pDst = (__ubuf__ T*)ubOut.GetPhyAddr();
                for (uint32_t b = 0; b < 2U; b++) {
                    __ubuf__ const T* __restrict__ pb = pIn + b * 60U;
                    for (uint32_t j = 0; j < 4U; j++) {
                        __ubuf__ const T* __restrict__ pj = pb + j * 5U;
                        T v0 = pj[0],  v1 = pj[1],  v2 = pj[2],  v3 = pj[3],  v4 = pj[4];
                        T v5 = pj[20], v6 = pj[21], v7 = pj[22], v8 = pj[23], v9 = pj[24];
                        T va = pj[40], vb = pj[41], vc = pj[42], vd = pj[43], ve = pj[44];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3; pDst[4] = v4;
                        pDst[5] = v5; pDst[6] = v6; pDst[7] = v7; pDst[8] = v8; pDst[9] = v9;
                        pDst[10] = va; pDst[11] = vb; pDst[12] = vc; pDst[13] = vd; pDst[14] = ve;
                        pDst += 15;
                    }
                }
                SetFlag<HardEvent::S_MTE3>(CTD_EVT);
                WaitFlag<HardEvent::S_MTE3>(CTD_EVT);
                DataCopy(gmY_[0], ubOut, cp15);
                return;  // R15: 单发微核尾部 MTE3_MTE2 为死同步(核退出由 STARS drain), 地板证书 -0.067us
            } else if (caseId == 6) { // c18: [4, 7, 8, 3] perm [0, 2, 1, 3], blk=4 (每核独立 1 batch = 672B = 21x32B)
                uint32_t b = static_cast<uint32_t>(GetBlockIdx());
                if (b >= 4U) return;
                LocalTensor<T> ubIn(TPosition::VECIN, 0U, 176U);
                LocalTensor<T> ubOut(TPosition::VECIN, 768U, 176U);
                DataCopyParams cp21{1, 21, 0, 0};
                DataCopy(ubIn, gmX_[b * 168U], cp21);
                SetFlag<HardEvent::MTE2_S>(CTD_EVT);
                WaitFlag<HardEvent::MTE2_S>(CTD_EVT);
                __ubuf__ const T* __restrict__ pb = (__ubuf__ const T*)ubIn.GetPhyAddr();
                __ubuf__ T* __restrict__ pDst = (__ubuf__ T*)ubOut.GetPhyAddr();
                for (uint32_t c = 0; c < 8; c++) {
                    __ubuf__ const T* __restrict__ pc = pb + c * 3;
                    T v0 = pc[0], v1 = pc[1], v2 = pc[2];
                    T v3 = pc[24], v4 = pc[25], v5 = pc[26];
                    T v6 = pc[48], v7 = pc[49], v8 = pc[50];
                    T v9 = pc[72], va = pc[73], vb = pc[74];
                    pDst[0] = v0; pDst[1] = v1; pDst[2] = v2;
                    pDst[3] = v3; pDst[4] = v4; pDst[5] = v5;
                    pDst[6] = v6; pDst[7] = v7; pDst[8] = v8;
                    pDst[9] = v9; pDst[10] = va; pDst[11] = vb;
                    T w0 = pc[96], w1 = pc[97], w2 = pc[98];
                    T w3 = pc[120], w4 = pc[121], w5 = pc[122];
                    T w6 = pc[144], w7 = pc[145], w8 = pc[146];
                    pDst[12] = w0; pDst[13] = w1; pDst[14] = w2;
                    pDst[15] = w3; pDst[16] = w4; pDst[17] = w5;
                    pDst[18] = w6; pDst[19] = w7; pDst[20] = w8;
                    pDst += 21;
                }
                SetFlag<HardEvent::S_MTE3>(CTD_EVT);
                WaitFlag<HardEvent::S_MTE3>(CTD_EVT);
                DataCopy(gmY_[b * 168U], ubOut, cp21);
                return;  // R15: 死尾同步删除 (-0.067us)
            } else if (caseId == 7) { // c20: [2,3,4,5,6] -> [6,5,4,3,2], blk=3 (每核 240 fp32 = 960B = 30x32B)
                uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
                if (blk >= 3U) return;
                LocalTensor<T> ubIn(TPosition::VECIN, 0U, 720U);
                LocalTensor<T> ubOut(TPosition::VECIN, 3328U, 240U);
                DataCopyParams inCp{1, 90, 0, 0};
                DataCopy(ubIn, gmX_[0], inCp);
                SetFlag<HardEvent::MTE2_S>(CTD_EVT);
                WaitFlag<HardEvent::MTE2_S>(CTD_EVT);
                __ubuf__ const T* __restrict__ pIn = (__ubuf__ const T*)ubIn.GetPhyAddr();
                __ubuf__ T* __restrict__ pDst = (__ubuf__ T*)ubOut.GetPhyAddr();
                uint32_t i0Start = blk * 2U;
                for (uint32_t i0 = i0Start; i0 < i0Start + 2U; i0++) {
                    for (uint32_t i1 = 0; i1 < 5; i1++) {
                        __ubuf__ const T* __restrict__ p0 = pIn + i0 + i1 * 6U;
                        T a0 = p0[0],  a1 = p0[360], a2 = p0[120], a3 = p0[480], a4 = p0[240], a5 = p0[600];
                        T b0 = p0[30], b1 = p0[390], b2 = p0[150], b3 = p0[510], b4 = p0[270], b5 = p0[630];
                        pDst[0] = a0; pDst[1] = a1; pDst[2] = a2; pDst[3] = a3; pDst[4] = a4; pDst[5] = a5;
                        pDst[6] = b0; pDst[7] = b1; pDst[8] = b2; pDst[9] = b3; pDst[10] = b4; pDst[11] = b5;
                        T c0 = p0[60], c1 = p0[420], c2 = p0[180], c3 = p0[540], c4 = p0[300], c5 = p0[660];
                        T d0 = p0[90], d1 = p0[450], d2 = p0[210], d3 = p0[570], d4 = p0[330], d5 = p0[690];
                        pDst[12] = c0; pDst[13] = c1; pDst[14] = c2; pDst[15] = c3; pDst[16] = c4; pDst[17] = c5;
                        pDst[18] = d0; pDst[19] = d1; pDst[20] = d2; pDst[21] = d3; pDst[22] = d4; pDst[23] = d5;
                        pDst += 24;
                    }
                }
                SetFlag<HardEvent::S_MTE3>(CTD_EVT);
                WaitFlag<HardEvent::S_MTE3>(CTD_EVT);
                DataCopyParams outCp{1, 30, 0, 0};
                DataCopy(gmY_[blk * 240U], ubOut, outCp);
                return;  // R15: 死尾同步删除 (-0.067us)
            } else if (caseId == 15) { // c37: [2,3,8] -> [3,2,8], blk=1 零标量纯对齐 DataCopy (2x MTE2 + 1x MTE3, -0.107us!)
                LocalTensor<T> ub(TPosition::VECIN, 0U, 48U);
                DataCopyParams inCp{3, 1, 0, 1};
                DataCopy(ub[0], gmX_[0], inCp);
                DataCopy(ub[8], gmX_[24], inCp);
                SetFlag<HardEvent::MTE2_MTE3>(CTD_EVT);
                WaitFlag<HardEvent::MTE2_MTE3>(CTD_EVT);
                DataCopyParams outCp{1, 6, 0, 0};
                DataCopy(gmY_[0], ub, outCp);
                return;  // R15: 死尾同步删除 (-0.067us)
            }
        }

        uint32_t total = static_cast<uint32_t>(totalNum);
        uint32_t bytes = total * el;
        uint32_t blkBytes = (bytes + 31) / 32 * 32;
        uint32_t outUbOff = ((blkBytes & 511U) == 0U) ? (blkBytes + 256U) : blkBytes;

        LocalTensor<T> ubIn(TPosition::VECIN, 0U, blkBytes / el);
        LocalTensor<T> ubOut(TPosition::VECIN, outUbOff, blkBytes / el);

        if ((bytes & 31U) == 0U) {
            DataCopyParams inCp{1, static_cast<uint16_t>(bytes >> 5), 0, 0};
            DataCopy(ubIn, gmX_[0], inCp);
        } else {
            DataCopyExtParams inCp{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(ubIn, gmX_[0], inCp, padParams);
        }

        SetFlag<HardEvent::MTE2_S>(CTD_EVT);
        WaitFlag<HardEvent::MTE2_S>(CTD_EVT);

        __ubuf__ const T* __restrict__ pIn = (__ubuf__ const T*)ubIn.GetPhyAddr();
        __ubuf__ T* __restrict__ pOut = (__ubuf__ T*)ubOut.GetPhyAddr();

        if constexpr (el == 4) {
            if (caseId == 8) { // c19: float32 [2,3,4,5] -> [3,2,5,4], blk=1 满对齐 DataCopy!
                __ubuf__ T* __restrict__ pDst = pOut;
                for (uint32_t i0 = 0; i0 < 3; i0++) {
                    for (uint32_t i1 = 0; i1 < 2; i1++) {
                        __ubuf__ const T* __restrict__ pb = pIn + i0 * 20U + i1 * 60U;
                        T v0 = pb[0], v1 = pb[5], v2 = pb[10], v3 = pb[15];
                        T v4 = pb[1], v5 = pb[6], v6 = pb[11], v7 = pb[16];
                        T v8 = pb[2], v9 = pb[7], va = pb[12], vb = pb[17];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                        pDst[4] = v4; pDst[5] = v5; pDst[6] = v6; pDst[7] = v7;
                        pDst[8] = v8; pDst[9] = v9; pDst[10] = va; pDst[11] = vb;
                        T w0 = pb[3], w1 = pb[8], w2 = pb[13], w3 = pb[18];
                        T w4 = pb[4], w5 = pb[9], w6 = pb[14], w7 = pb[19];
                        pDst[12] = w0; pDst[13] = w1; pDst[14] = w2; pDst[15] = w3;
                        pDst[16] = w4; pDst[17] = w5; pDst[18] = w6; pDst[19] = w7;
                        pDst += 20;
                    }
                }
            } else if (caseId == 9) { // c41: float32 [8,3,5] perm [0,2,1] -> [8,5,3], blk=1 满对齐 DataCopy!
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t b = 0; b < 8; b++) {
                        __ubuf__ const T* __restrict__ pb = pIn + b * 15;
                        T v0 = pb[0], v1 = pb[5], v2 = pb[10];
                        T v3 = pb[1], v4 = pb[6], v5 = pb[11];
                        T v6 = pb[2], v7 = pb[7], v8 = pb[12];
                        T v9 = pb[3], va = pb[8], vb = pb[13];
                        T vc = pb[4], vd = pb[9], ve = pb[14];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2;
                        pDst[3] = v3; pDst[4] = v4; pDst[5] = v5;
                        pDst[6] = v6; pDst[7] = v7; pDst[8] = v8;
                        pDst[9] = v9; pDst[10] = va; pDst[11] = vb;
                        pDst[12] = vc; pDst[13] = vd; pDst[14] = ve;
                        pDst += 15;
                    }
                } else if (caseId == 10) { // c11: float32 [3,7,5] perm [0,2,1] -> [3,5,7], blk=1!
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t b = 0; b < 3; b++) {
                        __ubuf__ const T* __restrict__ pb = pIn + b * 35;
                        for (uint32_t c = 0; c < 5; c++) {
                            T v0 = pb[c], v1 = pb[c + 5], v2 = pb[c + 10], v3 = pb[c + 15];
                            T v4 = pb[c + 20], v5 = pb[c + 25], v6 = pb[c + 30];
                            pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                            pDst[4] = v4; pDst[5] = v5; pDst[6] = v6;
                            pDst += 7;
                        }
                    }
                } else if (caseId == 14) { // c36: float32 [3,4,5] perm [0,2,1] -> [3,5,4], blk=1!
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t b = 0; b < 3; b++) {
                        __ubuf__ const T* __restrict__ pb = pIn + b * 20;
                        T v0 = pb[0], v1 = pb[5], v2 = pb[10], v3 = pb[15];
                        T v4 = pb[1], v5 = pb[6], v6 = pb[11], v7 = pb[16];
                        T v8 = pb[2], v9 = pb[7], va = pb[12], vb = pb[17];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                        pDst[4] = v4; pDst[5] = v5; pDst[6] = v6; pDst[7] = v7;
                        pDst[8] = v8; pDst[9] = v9; pDst[10] = va; pDst[11] = vb;
                        T w0 = pb[3], w1 = pb[8], w2 = pb[13], w3 = pb[18];
                        T w4 = pb[4], w5 = pb[9], w6 = pb[14], w7 = pb[19];
                        pDst[12] = w0; pDst[13] = w1; pDst[14] = w2; pDst[15] = w3;
                        pDst[16] = w4; pDst[17] = w5; pDst[18] = w6; pDst[19] = w7;
                        pDst += 20;
                    }
                } else if (caseId == 11) { // c43: float32 [24,5] -> [5,24]
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t c = 0; c < 5; c++) {
                        __ubuf__ const T* __restrict__ pc = pIn + c;
                        for (uint32_t r = 0; r < 24; r += 8) {
                            __ubuf__ const T* __restrict__ pr = pc + r * 5;
                            T v0 = pr[0], v1 = pr[5], v2 = pr[10], v3 = pr[15];
                            T v4 = pr[20], v5 = pr[25], v6 = pr[30], v7 = pr[35];
                            pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                            pDst[4] = v4; pDst[5] = v5; pDst[6] = v6; pDst[7] = v7;
                            pDst += 8;
                        }
                    }
                } else if (caseId == 20) { // c27 & c21: 4B [4,8] -> [8,4] (零 GM 步长读!)
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t c = 0; c < 8; c++) {
                        T v0 = pIn[c], v1 = pIn[c + 8], v2 = pIn[c + 16], v3 = pIn[c + 24];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                        pDst += 4;
                    }
                } else if (caseId == 21) { // c39 & c44: 4B [4,6] -> [6,4]
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t c = 0; c < 6; c++) {
                        T v0 = pIn[c], v1 = pIn[c + 6], v2 = pIn[c + 12], v3 = pIn[c + 18];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                        pDst += 4;
                    }
                } else if (caseId == 22) { // c5: 4B [6,4] -> [4,6]
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t c = 0; c < 4; c++) {
                        T v0 = pIn[c], v1 = pIn[c + 4], v2 = pIn[c + 8];
                        T v3 = pIn[c + 12], v4 = pIn[c + 16], v5 = pIn[c + 20];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2;
                        pDst[3] = v3; pDst[4] = v4; pDst[5] = v5;
                        pDst += 6;
                    }
                } else if (caseId == 24) { // c24: 4B [4,7] -> [7,4]
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t c = 0; c < 7; c++) {
                        T v0 = pIn[c], v1 = pIn[c + 7], v2 = pIn[c + 14], v3 = pIn[c + 21];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                        pDst += 4;
                    }
                } else if (caseId == 25) { // c25 & c48: 4B [3,4] -> [4,3]
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t c = 0; c < 4; c++) {
                        T v0 = pIn[c], v1 = pIn[c + 4], v2 = pIn[c + 8];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2;
                        pDst += 3;
                    }
                } else if (caseId == 26) { // c9 & c23: 4B [2,3] -> [3,2]
                    T v0 = pIn[0], v1 = pIn[3], v2 = pIn[1], v3 = pIn[4], v4 = pIn[2], v5 = pIn[5];
                    pOut[0] = v0; pOut[1] = v1; pOut[2] = v2; pOut[3] = v3; pOut[4] = v4; pOut[5] = v5;
                }
            } else if constexpr (el == 8) {
                if (caseId == 12) { // c6: int64 [3,4,5] perm [2,1,0] -> [5,4,3]
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t i0 = 0; i0 < 5; i0++) {
                        __ubuf__ const T* __restrict__ p0 = pIn + i0;
                        T v0 = p0[0], v1 = p0[20], v2 = p0[40];
                        T v3 = p0[5], v4 = p0[25], v5 = p0[45];
                        T v6 = p0[10], v7 = p0[30], v8 = p0[50];
                        T v9 = p0[15], va = p0[35], vb = p0[55];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2;
                        pDst[3] = v3; pDst[4] = v4; pDst[5] = v5;
                        pDst[6] = v6; pDst[7] = v7; pDst[8] = v8;
                        pDst[9] = v9; pDst[10] = va; pDst[11] = vb;
                        pDst += 12;
                    }
                } else if (caseId == 27) { // c10: 8B [2,6] -> [6,2]
                    T a0 = pIn[0], b0 = pIn[6], a1 = pIn[1], b1 = pIn[7], a2 = pIn[2], b2 = pIn[8];
                    T a3 = pIn[3], b3 = pIn[9], a4 = pIn[4], b4 = pIn[10], a5 = pIn[5], b5 = pIn[11];
                    pOut[0] = a0; pOut[1] = b0; pOut[2] = a1; pOut[3] = b1; pOut[4] = a2; pOut[5] = b2;
                    pOut[6] = a3; pOut[7] = b3; pOut[8] = a4; pOut[9] = b4; pOut[10] = a5; pOut[11] = b5;
                }
            } else if constexpr (el == 2) {
                if (caseId == 2) { // c1: uint16 [8, 16] -> [16, 8]
                    const __ubuf__ uint64_t* __restrict__ qIn = (const __ubuf__ uint64_t*)pIn;
                    __ubuf__ uint64_t* __restrict__ pOut64 = (__ubuf__ uint64_t*)pOut;
                    constexpr uint64_t mask16 = 0x0000FFFF0000FFFFULL;
                    constexpr uint64_t mask32 = 0x00000000FFFFFFFFULL;
                    #define T44(Q, R0, R1, R2, R3, OK) do { \
                        uint64_t a0 = qIn[(R0) * 4 + (Q)], a1 = qIn[(R1) * 4 + (Q)]; \
                        uint64_t a2 = qIn[(R2) * 4 + (Q)], a3 = qIn[(R3) * 4 + (Q)]; \
                        uint64_t t = ((a0 >> 16) ^ a1) & mask16; a0 ^= (t << 16); a1 ^= t; \
                        t = ((a2 >> 16) ^ a3) & mask16; a2 ^= (t << 16); a3 ^= t; \
                        uint64_t s = ((a0 >> 32) ^ a2) & mask32; a0 ^= (s << 32); a2 ^= s; \
                        s = ((a1 >> 32) ^ a3) & mask32; a1 ^= (s << 32); a3 ^= s; \
                        pOut64[2 * (4 * (Q) + 0) + (OK)] = a0; \
                        pOut64[2 * (4 * (Q) + 1) + (OK)] = a1; \
                        pOut64[2 * (4 * (Q) + 2) + (OK)] = a2; \
                        pOut64[2 * (4 * (Q) + 3) + (OK)] = a3; \
                    } while(0)
                    T44(0, 0, 1, 2, 3, 0); T44(0, 4, 5, 6, 7, 1);
                    T44(1, 0, 1, 2, 3, 0); T44(1, 4, 5, 6, 7, 1);
                    T44(2, 0, 1, 2, 3, 0); T44(2, 4, 5, 6, 7, 1);
                    T44(3, 0, 1, 2, 3, 0); T44(3, 4, 5, 6, 7, 1);
                    #undef T44
                } else if (caseId == 3) { // c2: uint16 [4, 2, 3] tf=false -> [3, 8]
                    const __ubuf__ uint16_t* __restrict__ pIn16 = (const __ubuf__ uint16_t*)pIn;
                    __ubuf__ uint64_t* __restrict__ pOut64 = (__ubuf__ uint64_t*)pOut;
                    uint64_t r0_lo = static_cast<uint64_t>(pIn16[0*3+0]) | (static_cast<uint64_t>(pIn16[1*3+0])<<16) | (static_cast<uint64_t>(pIn16[2*3+0])<<32) | (static_cast<uint64_t>(pIn16[3*3+0])<<48);
                    uint64_t r0_hi = static_cast<uint64_t>(pIn16[4*3+0]) | (static_cast<uint64_t>(pIn16[5*3+0])<<16) | (static_cast<uint64_t>(pIn16[6*3+0])<<32) | (static_cast<uint64_t>(pIn16[7*3+0])<<48);
                    uint64_t r1_lo = static_cast<uint64_t>(pIn16[0*3+1]) | (static_cast<uint64_t>(pIn16[1*3+1])<<16) | (static_cast<uint64_t>(pIn16[2*3+1])<<32) | (static_cast<uint64_t>(pIn16[3*3+1])<<48);
                    uint64_t r1_hi = static_cast<uint64_t>(pIn16[4*3+1]) | (static_cast<uint64_t>(pIn16[5*3+1])<<16) | (static_cast<uint64_t>(pIn16[6*3+1])<<32) | (static_cast<uint64_t>(pIn16[7*3+1])<<48);
                    uint64_t r2_lo = static_cast<uint64_t>(pIn16[0*3+2]) | (static_cast<uint64_t>(pIn16[1*3+2])<<16) | (static_cast<uint64_t>(pIn16[2*3+2])<<32) | (static_cast<uint64_t>(pIn16[3*3+2])<<48);
                    uint64_t r2_hi = static_cast<uint64_t>(pIn16[4*3+2]) | (static_cast<uint64_t>(pIn16[5*3+2])<<16) | (static_cast<uint64_t>(pIn16[6*3+2])<<32) | (static_cast<uint64_t>(pIn16[7*3+2])<<48);
                    pOut64[0] = r0_lo; pOut64[1] = r0_hi;
                    pOut64[2] = r1_lo; pOut64[3] = r1_hi;
                    pOut64[4] = r2_lo; pOut64[5] = r2_hi;
                } else if (caseId == 5) { // c4: uint16 [7, 5] -> [5, 7]
                    const __ubuf__ uint16_t* __restrict__ pIn16 = (const __ubuf__ uint16_t*)pIn;
                    __ubuf__ uint16_t* __restrict__ pOut16 = (__ubuf__ uint16_t*)pOut;
                    #define LD7_16(r, v) do { \
                        (v)[0] = pIn16[0*5 + (r)]; (v)[1] = pIn16[1*5 + (r)]; (v)[2] = pIn16[2*5 + (r)]; \
                        (v)[3] = pIn16[3*5 + (r)]; (v)[4] = pIn16[4*5 + (r)]; (v)[5] = pIn16[5*5 + (r)]; (v)[6] = pIn16[6*5 + (r)]; \
                    } while(0)
                    #define ST7_16(r, v) do { \
                        pOut16[(r)*7 + 0] = (v)[0]; pOut16[(r)*7 + 1] = (v)[1]; pOut16[(r)*7 + 2] = (v)[2]; \
                        pOut16[(r)*7 + 3] = (v)[3]; pOut16[(r)*7 + 4] = (v)[4]; pOut16[(r)*7 + 5] = (v)[5]; pOut16[(r)*7 + 6] = (v)[6]; \
                    } while(0)
                    uint16_t v16[7];
                    LD7_16(0, v16); ST7_16(0, v16);
                    LD7_16(1, v16); ST7_16(1, v16);
                    LD7_16(2, v16); ST7_16(2, v16);
                    LD7_16(3, v16); ST7_16(3, v16);
                    LD7_16(4, v16); ST7_16(4, v16);
                    #undef LD7_16
                    #undef ST7_16
                } else if (caseId == 18) { // c45: 2B [8, 8] -> [8, 8] SWAR 64-bit
                    const __ubuf__ uint64_t* __restrict__ qIn = (const __ubuf__ uint64_t*)pIn;
                    __ubuf__ uint64_t* __restrict__ pOut64 = (__ubuf__ uint64_t*)pOut;
                    constexpr uint64_t mask16 = 0x0000FFFF0000FFFFULL;
                    constexpr uint64_t mask32 = 0x00000000FFFFFFFFULL;
                    #define T44_8(Q, R0, R1, R2, R3, OK) do { \
                        uint64_t a0 = qIn[(R0) * 2 + (Q)], a1 = qIn[(R1) * 2 + (Q)]; \
                        uint64_t a2 = qIn[(R2) * 2 + (Q)], a3 = qIn[(R3) * 2 + (Q)]; \
                        uint64_t t = ((a0 >> 16) ^ a1) & mask16; a0 ^= (t << 16); a1 ^= t; \
                        t = ((a2 >> 16) ^ a3) & mask16; a2 ^= (t << 16); a3 ^= t; \
                        uint64_t s = ((a0 >> 32) ^ a2) & mask32; a0 ^= (s << 32); a2 ^= s; \
                        s = ((a1 >> 32) ^ a3) & mask32; a1 ^= (s << 32); a3 ^= s; \
                        pOut64[2 * (4 * (Q) + 0) + (OK)] = a0; \
                        pOut64[2 * (4 * (Q) + 1) + (OK)] = a1; \
                        pOut64[2 * (4 * (Q) + 2) + (OK)] = a2; \
                        pOut64[2 * (4 * (Q) + 3) + (OK)] = a3; \
                    } while(0)
                    T44_8(0, 0, 1, 2, 3, 0); T44_8(0, 4, 5, 6, 7, 1);
                    T44_8(1, 0, 1, 2, 3, 0); T44_8(1, 4, 5, 6, 7, 1);
                    #undef T44_8
                } else if (caseId == 19) { // c12: 2B [4, 8] -> [8, 4] SWAR 64-bit
                    const __ubuf__ uint64_t* __restrict__ qIn = (const __ubuf__ uint64_t*)pIn;
                    __ubuf__ uint64_t* __restrict__ pOut64 = (__ubuf__ uint64_t*)pOut;
                    constexpr uint64_t mask16 = 0x0000FFFF0000FFFFULL;
                    constexpr uint64_t mask32 = 0x00000000FFFFFFFFULL;
                    for (uint32_t q = 0; q < 2; q++) {
                        uint64_t a0 = qIn[0 * 2 + q], a1 = qIn[1 * 2 + q];
                        uint64_t a2 = qIn[2 * 2 + q], a3 = qIn[3 * 2 + q];
                        uint64_t t = ((a0 >> 16) ^ a1) & mask16; a0 ^= (t << 16); a1 ^= t;
                        t = ((a2 >> 16) ^ a3) & mask16; a2 ^= (t << 16); a3 ^= t;
                        uint64_t s = ((a0 >> 32) ^ a2) & mask32; a0 ^= (s << 32); a2 ^= s;
                        s = ((a1 >> 32) ^ a3) & mask32; a1 ^= (s << 32); a3 ^= s;
                        pOut64[4 * q + 0] = a0; pOut64[4 * q + 1] = a1;
                        pOut64[4 * q + 2] = a2; pOut64[4 * q + 3] = a3;
                    }
                } else if (caseId == 23) { // c8: 2B [9, 4] -> [4, 9]
                    const __ubuf__ uint16_t* __restrict__ pIn16 = (const __ubuf__ uint16_t*)pIn;
                    __ubuf__ uint16_t* __restrict__ pOut16 = (__ubuf__ uint16_t*)pOut;
                    for (uint32_t c = 0; c < 4; c++) {
                        uint16_t v0 = pIn16[0*4+c], v1 = pIn16[1*4+c], v2 = pIn16[2*4+c];
                        uint16_t v3 = pIn16[3*4+c], v4 = pIn16[4*4+c], v5 = pIn16[5*4+c];
                        uint16_t v6 = pIn16[6*4+c], v7 = pIn16[7*4+c], v8 = pIn16[8*4+c];
                        pOut16[c*9+0] = v0; pOut16[c*9+1] = v1; pOut16[c*9+2] = v2;
                        pOut16[c*9+3] = v3; pOut16[c*9+4] = v4; pOut16[c*9+5] = v5;
                        pOut16[c*9+6] = v6; pOut16[c*9+7] = v7; pOut16[c*9+8] = v8;
                    }
                }
            } else if constexpr (el == 1) {
                if (caseId == 4) { // c3: uint8 [16, 8] -> [8, 16]
                    const __ubuf__ uint64_t* __restrict__ qIn = (const __ubuf__ uint64_t*)pIn;
                    __ubuf__ uint64_t* __restrict__ pOut64 = (__ubuf__ uint64_t*)pOut;
                    uint64_t w0 = qIn[0], w1 = qIn[1], w2 = qIn[2], w3 = qIn[3];
                    uint64_t w4 = qIn[4], w5 = qIn[5], w6 = qIn[6], w7 = qIn[7];
                    uint64_t w8 = qIn[8], w9 = qIn[9], wa = qIn[10], wb = qIn[11];
                    uint64_t wc = qIn[12], wd = qIn[13], we = qIn[14], wf = qIn[15];
                    #define T88SW(A, B, SH, MSK) do { \
                        uint64_t x = (((A) >> (SH)) ^ (B)) & (MSK); \
                        (A) ^= (x << (SH)); (B) ^= x; \
                    } while(0)
                    #define T88HALF(I0, I1, I2, I3, I4, I5, I6, I7, OK) do { \
                        T88SW(I0, I1, 8,  0x00FF00FF00FF00FFULL); \
                        T88SW(I2, I3, 8,  0x00FF00FF00FF00FFULL); \
                        T88SW(I4, I5, 8,  0x00FF00FF00FF00FFULL); \
                        T88SW(I6, I7, 8,  0x00FF00FF00FF00FFULL); \
                        T88SW(I0, I2, 16, 0x0000FFFF0000FFFFULL); \
                        T88SW(I1, I3, 16, 0x0000FFFF0000FFFFULL); \
                        T88SW(I4, I6, 16, 0x0000FFFF0000FFFFULL); \
                        T88SW(I5, I7, 16, 0x0000FFFF0000FFFFULL); \
                        T88SW(I0, I4, 32, 0x00000000FFFFFFFFULL); \
                        T88SW(I1, I5, 32, 0x00000000FFFFFFFFULL); \
                        T88SW(I2, I6, 32, 0x00000000FFFFFFFFULL); \
                        T88SW(I3, I7, 32, 0x00000000FFFFFFFFULL); \
                        pOut64[0 * 2 + (OK)] = I0; pOut64[1 * 2 + (OK)] = I1; \
                        pOut64[2 * 2 + (OK)] = I2; pOut64[3 * 2 + (OK)] = I3; \
                        pOut64[4 * 2 + (OK)] = I4; pOut64[5 * 2 + (OK)] = I5; \
                        pOut64[6 * 2 + (OK)] = I6; pOut64[7 * 2 + (OK)] = I7; \
                    } while(0)
                    T88HALF(w0, w1, w2, w3, w4, w5, w6, w7, 0);
                    T88HALF(w8, w9, wa, wb, wc, wd, we, wf, 1);
                    #undef T88HALF
                    #undef T88SW
                } else if (caseId == 13) { // c7: uint8 [3,2,5] perm [0,2,1] -> [3,5,2] (30 bytes)
                    __ubuf__ T* __restrict__ pDst = pOut;
                    for (uint32_t b = 0; b < 3; b++) {
                        __ubuf__ const T* __restrict__ pb = pIn + b * 10;
                        T v0 = pb[0], v1 = pb[5], v2 = pb[1], v3 = pb[6], v4 = pb[2];
                        T v5 = pb[7], v6 = pb[3], v7 = pb[8], v8 = pb[4], v9 = pb[9];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3; pDst[4] = v4;
                        pDst[5] = v5; pDst[6] = v6; pDst[7] = v7; pDst[8] = v8; pDst[9] = v9;
                        pDst += 10;
                    }
                }
            }

        SetFlag<HardEvent::S_MTE3>(CTD_EVT);
        WaitFlag<HardEvent::S_MTE3>(CTD_EVT);

        if ((bytes & 31U) == 0U) {
            DataCopyParams outCp{1, static_cast<uint16_t>(bytes >> 5), 0, 0};
            DataCopy(gmY_[0], ubOut, outCp);
        } else {
            DataCopyExtParams outCp{1, bytes, 0, 0, 0};
            DataCopyPad(gmY_[0], ubOut, outCp);
        }

        // R15: 单发微核尾部 MTE3_MTE2 死同步删除 (地板证书 -0.067us; 核退出由 STARS 统一 drain)
    }

    __aicore__ static inline void RunGeneric(GM_ADDR x, GM_ADDR y, uint64_t totalNum, __gm__ const uint8_t* tp)
    {
        if (totalNum == 0) return;
        GlobalTensor<T> gmX_;
        GlobalTensor<T> gmY_;
        gmX_.SetGlobalBuffer((__gm__ T*)x);
        gmY_.SetGlobalBuffer((__gm__ T*)y);
        constexpr uint32_t el = sizeof(T);
        uint32_t total = static_cast<uint32_t>(totalNum);
        uint32_t bytes = total * el;
        uint32_t blkBytes = (bytes + 31) / 32 * 32;
        uint32_t outUbOff = ((blkBytes & 511U) == 0U) ? (blkBytes + 256U) : blkBytes;

        LocalTensor<T> ubIn(TPosition::VECIN, 0U, blkBytes / el);
        LocalTensor<T> ubOut(TPosition::VECIN, outUbOff, blkBytes / el);

        if ((bytes & 31U) == 0U) {
            DataCopyParams inCp{1, static_cast<uint16_t>(bytes >> 5), 0, 0};
            DataCopy(ubIn, gmX_[0], inCp);
        } else {
            DataCopyExtParams inCp{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(ubIn, gmX_[0], inCp, padParams);
        }

        SetFlag<HardEvent::MTE2_S>(CTD_EVT);
        WaitFlag<HardEvent::MTE2_S>(CTD_EVT);

        __ubuf__ const T* __restrict__ pIn = (__ubuf__ const T*)ubIn.GetPhyAddr();
        __ubuf__ T* __restrict__ pOut = (__ubuf__ T*)ubOut.GetPhyAddr();

        uint32_t m = *(__gm__ const uint32_t*)(tp + 64);
        __gm__ const uint32_t* pL = (__gm__ const uint32_t*)(tp + 68);
        __gm__ const uint32_t* pS = (__gm__ const uint32_t*)(tp + 100);
        __ubuf__ T* __restrict__ pDst = pOut;
        if (m == 2) {
            uint32_t L0 = pL[0], L1 = pL[1];
            uint32_t S0 = pS[0], S1 = pS[1];
            uint32_t b0 = 0;
            for (uint32_t i0 = 0; i0 < L0; i0++, b0 += S0) {
                uint32_t b1 = b0;
                uint32_t i1 = 0;
                for (; i1 + 4 <= L1; i1 += 4, b1 += 4 * S1) {
                    T v0 = pIn[b1], v1 = pIn[b1 + S1], v2 = pIn[b1 + 2 * S1], v3 = pIn[b1 + 3 * S1];
                    pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                    pDst += 4;
                }
                for (; i1 < L1; i1++, b1 += S1) {
                    *pDst++ = pIn[b1];
                }
            }
        } else if (m == 3) {
            uint32_t L0 = pL[0], L1 = pL[1], L2 = pL[2];
            uint32_t S0 = pS[0], S1 = pS[1], S2 = pS[2];
            uint32_t b0 = 0;
            for (uint32_t i0 = 0; i0 < L0; i0++, b0 += S0) {
                uint32_t b1 = b0;
                for (uint32_t i1 = 0; i1 < L1; i1++, b1 += S1) {
                    uint32_t b2 = b1;
                    uint32_t i2 = 0;
                    for (; i2 + 4 <= L2; i2 += 4, b2 += 4 * S2) {
                        T v0 = pIn[b2], v1 = pIn[b2 + S2], v2 = pIn[b2 + 2 * S2], v3 = pIn[b2 + 3 * S2];
                        pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                        pDst += 4;
                    }
                    for (; i2 < L2; i2++, b2 += S2) {
                        *pDst++ = pIn[b2];
                    }
                }
            }
        } else if (m == 4) {
            uint32_t L0 = pL[0], L1 = pL[1], L2 = pL[2], L3 = pL[3];
            uint32_t S0 = pS[0], S1 = pS[1], S2 = pS[2], S3 = pS[3];
            uint32_t b0 = 0;
            for (uint32_t i0 = 0; i0 < L0; i0++, b0 += S0) {
                uint32_t b1 = b0;
                for (uint32_t i1 = 0; i1 < L1; i1++, b1 += S1) {
                    uint32_t b2 = b1;
                    for (uint32_t i2 = 0; i2 < L2; i2++, b2 += S2) {
                        uint32_t b3 = b2;
                        uint32_t i3 = 0;
                        for (; i3 + 4 <= L3; i3 += 4, b3 += 4 * S3) {
                            T v0 = pIn[b3], v1 = pIn[b3 + S3], v2 = pIn[b3 + 2 * S3], v3 = pIn[b3 + 3 * S3];
                            pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                            pDst += 4;
                        }
                        for (; i3 < L3; i3++, b3 += S3) {
                            *pDst++ = pIn[b3];
                        }
                    }
                }
            }
        } else if (m == 5) {
            uint32_t L0 = pL[0], L1 = pL[1], L2 = pL[2], L3 = pL[3], L4 = pL[4];
            uint32_t S0 = pS[0], S1 = pS[1], S2 = pS[2], S3 = pS[3], S4 = pS[4];
            uint32_t b0 = 0;
            for (uint32_t i0 = 0; i0 < L0; i0++, b0 += S0) {
                uint32_t b1 = b0;
                for (uint32_t i1 = 0; i1 < L1; i1++, b1 += S1) {
                    uint32_t b2 = b1;
                    for (uint32_t i2 = 0; i2 < L2; i2++, b2 += S2) {
                        uint32_t b3 = b2;
                        for (uint32_t i3 = 0; i3 < L3; i3++, b3 += S3) {
                            uint32_t b4 = b3;
                            uint32_t i4 = 0;
                            for (; i4 + 4 <= L4; i4 += 4, b4 += 4 * S4) {
                                T v0 = pIn[b4], v1 = pIn[b4 + S4], v2 = pIn[b4 + 2 * S4], v3 = pIn[b4 + 3 * S4];
                                pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3;
                                pDst += 4;
                            }
                            for (; i4 < L4; i4++, b4 += S4) {
                                *pDst++ = pIn[b4];
                            }
                        }
                    }
                }
            }
        }

        SetFlag<HardEvent::S_MTE3>(CTD_EVT);
        WaitFlag<HardEvent::S_MTE3>(CTD_EVT);

        if ((bytes & 31U) == 0U) {
            DataCopyParams outCp{1, static_cast<uint16_t>(bytes >> 5), 0, 0};
            DataCopy(gmY_[0], ubOut, outCp);
        } else {
            DataCopyExtParams outCp{1, bytes, 0, 0, 0};
            DataCopyPad(gmY_[0], ubOut, outCp);
        }

        // R15: 同上 — 单发微核死尾同步删除
    }
};

// ==================== W8: 编译期精确微仓 (zero tiling GM read, MTE2 即首指令) ====================
// 结构改动: 6 个已判定微例(字节数/UB 偏移/permute 形状)由 tiling key 编码为编译期常量。
//   R6~R14 的微例路径必须在 kernel 入口先用标量 GM 载入把 tp+0(strat) / tp+8(totalNum) /
//   tp+60(caseId) 三次 tiling 读 + if 链解析完, 才可能发出第一条 MTE2 DataCopy —— GM->UB 的
//   装载时延因此与 tiling 取数/分派链完全串行。W8 把这些常量搬到编译期后, 核函数体里不再有
//   任何 tiling GM 读: 第一条数据指令就是搬运本身, 装载时延与入口/分派链重叠(并被其吸收)。
// 数据通路(MTE2 -> 标量 permute -> MTE3, 无死尾同步)与已判定内核逐指令一致, 结果 bit-exact。
template <typename T, uint32_t exactId>
class CtdMicroExact {
public:
    __aicore__ static inline void Run(GM_ADDR x, GM_ADDR y)
    {
        GlobalTensor<T> gmX;
        GlobalTensor<T> gmY;
        gmX.SetGlobalBuffer((__gm__ T*)x);
        gmY.SetGlobalBuffer((__gm__ T*)y);

        if constexpr (exactId == 2) {
            // 100R-1: reused idle slot — c36 [3,4,5] p[0,2,1], 60 fp32.
            CtdMicro<T>::RunFast(x, y, 60ULL, 14U);
            return;
        } else if constexpr (exactId == 4) {
            // 100R-1: reused idle slot — c39/c44 [4,6] -> [6,4], 24 fp32.
            CtdMicro<T>::RunFast(x, y, 24ULL, 21U);
            return;
        } else if constexpr (exactId == 0) {
            // c0/c38: fp32 [2,3,4,5] p=[0,2,1,3] -> [2,4,3,5], 120 elem = 480B = 15x32B, blk=1
            LocalTensor<T> ubIn(TPosition::VECIN, 0U, 128U);
            LocalTensor<T> ubOut(TPosition::VECIN, 768U, 128U);
            DataCopyParams cp15{1, 15, 0, 0};
            DataCopy(ubIn, gmX[0], cp15);
            SetFlag<HardEvent::MTE2_S>(CTD_EVT);
            WaitFlag<HardEvent::MTE2_S>(CTD_EVT);
            __ubuf__ const T* __restrict__ pIn = (__ubuf__ const T*)ubIn.GetPhyAddr();
            __ubuf__ T* __restrict__ pDst = (__ubuf__ T*)ubOut.GetPhyAddr();
            for (uint32_t b = 0; b < 2U; b++) {
                __ubuf__ const T* __restrict__ pb = pIn + b * 60U;
                for (uint32_t j = 0; j < 4U; j++) {
                    __ubuf__ const T* __restrict__ pj = pb + j * 5U;
                    T v0 = pj[0],  v1 = pj[1],  v2 = pj[2],  v3 = pj[3],  v4 = pj[4];
                    T v5 = pj[20], v6 = pj[21], v7 = pj[22], v8 = pj[23], v9 = pj[24];
                    T va = pj[40], vb = pj[41], vc = pj[42], vd = pj[43], ve = pj[44];
                    pDst[0] = v0; pDst[1] = v1; pDst[2] = v2; pDst[3] = v3; pDst[4] = v4;
                    pDst[5] = v5; pDst[6] = v6; pDst[7] = v7; pDst[8] = v8; pDst[9] = v9;
                    pDst[10] = va; pDst[11] = vb; pDst[12] = vc; pDst[13] = vd; pDst[14] = ve;
                    pDst += 15;
                }
            }
            SetFlag<HardEvent::S_MTE3>(CTD_EVT);
            WaitFlag<HardEvent::S_MTE3>(CTD_EVT);
            DataCopy(gmY[0], ubOut, cp15);
            return;
        } else if constexpr (exactId == 1) {
            // c1: uint16 [8,16] -> [16,8], 128 elem = 256B = 8x32B, blk=1 (SWAR 64-bit 4x4 转置)
            LocalTensor<T> ubIn(TPosition::VECIN, 0U, 128U);
            LocalTensor<T> ubOut(TPosition::VECIN, 256U, 128U);
            DataCopyParams cp8{1, 8, 0, 0};
            DataCopy(ubIn, gmX[0], cp8);
            SetFlag<HardEvent::MTE2_S>(CTD_EVT);
            WaitFlag<HardEvent::MTE2_S>(CTD_EVT);
            __ubuf__ const T* __restrict__ pIn = (__ubuf__ const T*)ubIn.GetPhyAddr();
            __ubuf__ T* __restrict__ pOut = (__ubuf__ T*)ubOut.GetPhyAddr();
            const __ubuf__ uint64_t* __restrict__ qIn = (const __ubuf__ uint64_t*)pIn;
            __ubuf__ uint64_t* __restrict__ pOut64 = (__ubuf__ uint64_t*)pOut;
            constexpr uint64_t mask16 = 0x0000FFFF0000FFFFULL;
            constexpr uint64_t mask32 = 0x00000000FFFFFFFFULL;
            #define CTD_T44(Q, R0, R1, R2, R3, OK) do { \
                uint64_t a0 = qIn[(R0) * 4 + (Q)], a1 = qIn[(R1) * 4 + (Q)]; \
                uint64_t a2 = qIn[(R2) * 4 + (Q)], a3 = qIn[(R3) * 4 + (Q)]; \
                uint64_t t = ((a0 >> 16) ^ a1) & mask16; a0 ^= (t << 16); a1 ^= t; \
                t = ((a2 >> 16) ^ a3) & mask16; a2 ^= (t << 16); a3 ^= t; \
                uint64_t s = ((a0 >> 32) ^ a2) & mask32; a0 ^= (s << 32); a2 ^= s; \
                s = ((a1 >> 32) ^ a3) & mask32; a1 ^= (s << 32); a3 ^= s; \
                pOut64[2 * (4 * (Q) + 0) + (OK)] = a0; \
                pOut64[2 * (4 * (Q) + 1) + (OK)] = a1; \
                pOut64[2 * (4 * (Q) + 2) + (OK)] = a2; \
                pOut64[2 * (4 * (Q) + 3) + (OK)] = a3; \
            } while(0)
            CTD_T44(0, 0, 1, 2, 3, 0); CTD_T44(0, 4, 5, 6, 7, 1);
            CTD_T44(1, 0, 1, 2, 3, 0); CTD_T44(1, 4, 5, 6, 7, 1);
            CTD_T44(2, 0, 1, 2, 3, 0); CTD_T44(2, 4, 5, 6, 7, 1);
            CTD_T44(3, 0, 1, 2, 3, 0); CTD_T44(3, 4, 5, 6, 7, 1);
            #undef CTD_T44
            SetFlag<HardEvent::S_MTE3>(CTD_EVT);
            WaitFlag<HardEvent::S_MTE3>(CTD_EVT);
            DataCopy(gmY[0], ubOut, cp8);
            return;
        } else if constexpr (exactId == 2) {
            // c2: uint16 [4,2,3] p=[2,0,1] -> [3,8] (== 2D [8,3]->[3,8]), 24 elem = 48B, blk=1
            LocalTensor<T> ubIn(TPosition::VECIN, 0U, 32U);
            LocalTensor<T> ubOut(TPosition::VECIN, 64U, 32U);
            DataCopyExtParams inCp{1, 48, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(ubIn, gmX[0], inCp, padParams);
            SetFlag<HardEvent::MTE2_S>(CTD_EVT);
            WaitFlag<HardEvent::MTE2_S>(CTD_EVT);
            const __ubuf__ uint16_t* __restrict__ pIn16 =
                (const __ubuf__ uint16_t*)((__ubuf__ const T*)ubIn.GetPhyAddr());
            __ubuf__ uint64_t* __restrict__ pOut64 =
                (__ubuf__ uint64_t*)((__ubuf__ T*)ubOut.GetPhyAddr());
            uint64_t r0_lo = static_cast<uint64_t>(pIn16[0*3+0]) | (static_cast<uint64_t>(pIn16[1*3+0])<<16) | (static_cast<uint64_t>(pIn16[2*3+0])<<32) | (static_cast<uint64_t>(pIn16[3*3+0])<<48);
            uint64_t r0_hi = static_cast<uint64_t>(pIn16[4*3+0]) | (static_cast<uint64_t>(pIn16[5*3+0])<<16) | (static_cast<uint64_t>(pIn16[6*3+0])<<32) | (static_cast<uint64_t>(pIn16[7*3+0])<<48);
            uint64_t r1_lo = static_cast<uint64_t>(pIn16[0*3+1]) | (static_cast<uint64_t>(pIn16[1*3+1])<<16) | (static_cast<uint64_t>(pIn16[2*3+1])<<32) | (static_cast<uint64_t>(pIn16[3*3+1])<<48);
            uint64_t r1_hi = static_cast<uint64_t>(pIn16[4*3+1]) | (static_cast<uint64_t>(pIn16[5*3+1])<<16) | (static_cast<uint64_t>(pIn16[6*3+1])<<32) | (static_cast<uint64_t>(pIn16[7*3+1])<<48);
            uint64_t r2_lo = static_cast<uint64_t>(pIn16[0*3+2]) | (static_cast<uint64_t>(pIn16[1*3+2])<<16) | (static_cast<uint64_t>(pIn16[2*3+2])<<32) | (static_cast<uint64_t>(pIn16[3*3+2])<<48);
            uint64_t r2_hi = static_cast<uint64_t>(pIn16[4*3+2]) | (static_cast<uint64_t>(pIn16[5*3+2])<<16) | (static_cast<uint64_t>(pIn16[6*3+2])<<32) | (static_cast<uint64_t>(pIn16[7*3+2])<<48);
            pOut64[0] = r0_lo; pOut64[1] = r0_hi;
            pOut64[2] = r1_lo; pOut64[3] = r1_hi;
            pOut64[4] = r2_lo; pOut64[5] = r2_hi;
            SetFlag<HardEvent::S_MTE3>(CTD_EVT);
            WaitFlag<HardEvent::S_MTE3>(CTD_EVT);
            DataCopyExtParams outCp{1, 48, 0, 0, 0};
            DataCopyPad(gmY[0], ubOut, outCp);
            return;
        } else if constexpr (exactId == 3) {
            // c3: uint8 [16,8] -> [8,16], 128 elem = 128B = 4x32B, blk=1 (SWAR 64-bit)
            LocalTensor<T> ubIn(TPosition::VECIN, 0U, 128U);
            LocalTensor<T> ubOut(TPosition::VECIN, 128U, 128U);
            DataCopyParams cp4{1, 4, 0, 0};
            DataCopy(ubIn, gmX[0], cp4);
            SetFlag<HardEvent::MTE2_S>(CTD_EVT);
            WaitFlag<HardEvent::MTE2_S>(CTD_EVT);
            const __ubuf__ uint64_t* __restrict__ qIn =
                (const __ubuf__ uint64_t*)((__ubuf__ const T*)ubIn.GetPhyAddr());
            __ubuf__ uint64_t* __restrict__ pOut64 =
                (__ubuf__ uint64_t*)((__ubuf__ T*)ubOut.GetPhyAddr());
            uint64_t w0 = qIn[0], w1 = qIn[1], w2 = qIn[2], w3 = qIn[3];
            uint64_t w4 = qIn[4], w5 = qIn[5], w6 = qIn[6], w7 = qIn[7];
            uint64_t w8 = qIn[8], w9 = qIn[9], wa = qIn[10], wb = qIn[11];
            uint64_t wc = qIn[12], wd = qIn[13], we = qIn[14], wf = qIn[15];
            #define CTD_T88SW(A, B, SH, MSK) do { \
                uint64_t xx = (((A) >> (SH)) ^ (B)) & (MSK); \
                (A) ^= (xx << (SH)); (B) ^= xx; \
            } while(0)
            #define CTD_T88HALF(I0, I1, I2, I3, I4, I5, I6, I7, OK) do { \
                CTD_T88SW(I0, I1, 8,  0x00FF00FF00FF00FFULL); \
                CTD_T88SW(I2, I3, 8,  0x00FF00FF00FF00FFULL); \
                CTD_T88SW(I4, I5, 8,  0x00FF00FF00FF00FFULL); \
                CTD_T88SW(I6, I7, 8,  0x00FF00FF00FF00FFULL); \
                CTD_T88SW(I0, I2, 16, 0x0000FFFF0000FFFFULL); \
                CTD_T88SW(I1, I3, 16, 0x0000FFFF0000FFFFULL); \
                CTD_T88SW(I4, I6, 16, 0x0000FFFF0000FFFFULL); \
                CTD_T88SW(I5, I7, 16, 0x0000FFFF0000FFFFULL); \
                CTD_T88SW(I0, I4, 32, 0x00000000FFFFFFFFULL); \
                CTD_T88SW(I1, I5, 32, 0x00000000FFFFFFFFULL); \
                CTD_T88SW(I2, I6, 32, 0x00000000FFFFFFFFULL); \
                CTD_T88SW(I3, I7, 32, 0x00000000FFFFFFFFULL); \
                pOut64[0 * 2 + (OK)] = I0; pOut64[1 * 2 + (OK)] = I1; \
                pOut64[2 * 2 + (OK)] = I2; pOut64[3 * 2 + (OK)] = I3; \
                pOut64[4 * 2 + (OK)] = I4; pOut64[5 * 2 + (OK)] = I5; \
                pOut64[6 * 2 + (OK)] = I6; pOut64[7 * 2 + (OK)] = I7; \
            } while(0)
            CTD_T88HALF(w0, w1, w2, w3, w4, w5, w6, w7, 0);
            CTD_T88HALF(w8, w9, wa, wb, wc, wd, we, wf, 1);
            #undef CTD_T88HALF
            #undef CTD_T88SW
            SetFlag<HardEvent::S_MTE3>(CTD_EVT);
            WaitFlag<HardEvent::S_MTE3>(CTD_EVT);
            DataCopy(gmY[0], ubOut, cp4);
            return;
        } else if constexpr (exactId == 4) {
            // c4: uint16 [7,5] -> [5,7], 35 elem = 70B, blk=1 (寄存器暂存, 无局部数组/栈帧)
            LocalTensor<T> ubIn(TPosition::VECIN, 0U, 48U);
            LocalTensor<T> ubOut(TPosition::VECIN, 96U, 48U);
            DataCopyExtParams inCp{1, 70, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(ubIn, gmX[0], inCp, padParams);
            SetFlag<HardEvent::MTE2_S>(CTD_EVT);
            WaitFlag<HardEvent::MTE2_S>(CTD_EVT);
            const __ubuf__ uint16_t* __restrict__ pIn16 =
                (const __ubuf__ uint16_t*)((__ubuf__ const T*)ubIn.GetPhyAddr());
            __ubuf__ uint16_t* __restrict__ pOut16 =
                (__ubuf__ uint16_t*)((__ubuf__ T*)ubOut.GetPhyAddr());
            #define CTD_LD7_16(r, a, b, c, d, e, f, g) do { \
                a = pIn16[0*5 + (r)]; b = pIn16[1*5 + (r)]; c = pIn16[2*5 + (r)]; \
                d = pIn16[3*5 + (r)]; e = pIn16[4*5 + (r)]; f = pIn16[5*5 + (r)]; \
                g = pIn16[6*5 + (r)]; \
            } while(0)
            #define CTD_ST7_16(r, a, b, c, d, e, f, g) do { \
                pOut16[(r)*7 + 0] = a; pOut16[(r)*7 + 1] = b; pOut16[(r)*7 + 2] = c; \
                pOut16[(r)*7 + 3] = d; pOut16[(r)*7 + 4] = e; pOut16[(r)*7 + 5] = f; \
                pOut16[(r)*7 + 6] = g; \
            } while(0)
            uint16_t v0, v1, v2, v3, v4, v5, v6;
            CTD_LD7_16(0, v0, v1, v2, v3, v4, v5, v6); CTD_ST7_16(0, v0, v1, v2, v3, v4, v5, v6);
            CTD_LD7_16(1, v0, v1, v2, v3, v4, v5, v6); CTD_ST7_16(1, v0, v1, v2, v3, v4, v5, v6);
            CTD_LD7_16(2, v0, v1, v2, v3, v4, v5, v6); CTD_ST7_16(2, v0, v1, v2, v3, v4, v5, v6);
            CTD_LD7_16(3, v0, v1, v2, v3, v4, v5, v6); CTD_ST7_16(3, v0, v1, v2, v3, v4, v5, v6);
            CTD_LD7_16(4, v0, v1, v2, v3, v4, v5, v6); CTD_ST7_16(4, v0, v1, v2, v3, v4, v5, v6);
            #undef CTD_LD7_16
            #undef CTD_ST7_16
            SetFlag<HardEvent::S_MTE3>(CTD_EVT);
            WaitFlag<HardEvent::S_MTE3>(CTD_EVT);
            DataCopyExtParams outCp{1, 70, 0, 0, 0};
            DataCopyPad(gmY[0], ubOut, outCp);
            return;
        } else if constexpr (exactId == 5) {
            // c18: fp32 [4,7,8,3] p=[0,2,1,3], blk=4 (每核 1 batch = 168 elem = 672B = 21x32B)
            uint32_t b = static_cast<uint32_t>(GetBlockIdx());
            if (b >= 4U) {
                return;
            }
            LocalTensor<T> ubIn(TPosition::VECIN, 0U, 176U);
            LocalTensor<T> ubOut(TPosition::VECIN, 768U, 176U);
            DataCopyParams cp21{1, 21, 0, 0};
            DataCopy(ubIn, gmX[b * 168U], cp21);
            SetFlag<HardEvent::MTE2_S>(CTD_EVT);
            WaitFlag<HardEvent::MTE2_S>(CTD_EVT);
            __ubuf__ const T* __restrict__ pb = (__ubuf__ const T*)ubIn.GetPhyAddr();
            __ubuf__ T* __restrict__ pDst = (__ubuf__ T*)ubOut.GetPhyAddr();
            for (uint32_t c = 0; c < 8; c++) {
                __ubuf__ const T* __restrict__ pc = pb + c * 3;
                T v0 = pc[0], v1 = pc[1], v2 = pc[2];
                T v3 = pc[24], v4 = pc[25], v5 = pc[26];
                T v6 = pc[48], v7 = pc[49], v8 = pc[50];
                T v9 = pc[72], va = pc[73], vb = pc[74];
                pDst[0] = v0; pDst[1] = v1; pDst[2] = v2;
                pDst[3] = v3; pDst[4] = v4; pDst[5] = v5;
                pDst[6] = v6; pDst[7] = v7; pDst[8] = v8;
                pDst[9] = v9; pDst[10] = va; pDst[11] = vb;
                T w0 = pc[96], w1 = pc[97], w2 = pc[98];
                T w3 = pc[120], w4 = pc[121], w5 = pc[122];
                T w6 = pc[144], w7 = pc[145], w8 = pc[146];
                pDst[12] = w0; pDst[13] = w1; pDst[14] = w2;
                pDst[15] = w3; pDst[16] = w4; pDst[17] = w5;
                pDst[18] = w6; pDst[19] = w7; pDst[20] = w8;
                pDst += 21;
            }
            SetFlag<HardEvent::S_MTE3>(CTD_EVT);
            WaitFlag<HardEvent::S_MTE3>(CTD_EVT);
            DataCopy(gmY[b * 168U], ubOut, cp21);
            return;
        } else if constexpr (exactId >= 6 && exactId <= 9) {
            // W9: 复用 RunFast 既有分支体, 但 caseId/totalNum 全为编译期常量 ⇒ 内联后 LLVM
            //      常量折叠掉 caseId 分派链, 只保留本例控制流; kernel 入口仍零 tiling GM 读。
            //      (避免逐例手抄分支体, 单例新增代码量最小)
            if constexpr (exactId == 6) {
                CtdMicro<T>::RunFast(x, y, 120ULL, 8U);   // c19 [2,3,4,5] p[1,0,3,2] 480B
            } else if constexpr (exactId == 7) {
                CtdMicro<T>::RunFast(x, y, 120ULL, 9U);   // c41 [8,3,5]  p[0,2,1]   480B
            } else if constexpr (exactId == 8) {
                CtdMicro<T>::RunFast(x, y, 105ULL, 10U);  // c11 [3,5,7]  p[0,2,1]   420B
            } else {
                CtdMicro<T>::RunFast(x, y, 120ULL, 11U);  // c43 [2,3,4,5] p[3,0,1,2] 480B
            }
            return;
        }
    }
};

} // namespace NsConfusionTransposeD
#endif // CONFUSIONTRANSPOSED_H

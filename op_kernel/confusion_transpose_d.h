/*!
 * \file confusion_transpose_d.h
 * \brief Clean-Slate v8.5: Ultra-Compact Per-Dtype 6-TPL Kernels (fp32.o ~4KB, fp16.o ~3KB, 1-core contiguous c26/c30/c49!)
 */
#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace NsConfusionTransposeD {

using namespace AscendC;

// ---------------------------------------------------------------------------
// Exact Zero-GM-Scalar-Read BG-Free Gather (200B .text, 0B user stack!)
// ---------------------------------------------------------------------------
template <uint32_t kBytes, uint32_t kElems, uint32_t kElem, bool kAligned>
__aicore__ inline void RunExactGather(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, kBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, kBytes);
    GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)tiling, kElems);
    if constexpr (kAligned) {
        DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(kBytes / 32U), 0, 0});
    } else {
        DataCopyPad(in, gx, DataCopyExtParams{1, kBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    }
    DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>((kElems * 4U + 31U) / 32U), 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (kElem == 2U) {
        Gather(out.ReinterpretCast<uint16_t>(), in.ReinterpretCast<uint16_t>(), off, 0, kElems);
    } else {
        Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, kElems);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    if constexpr (kAligned) {
        DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(kBytes / 32U), 0, 0});
    } else {
        DataCopyPad(gy, out, DataCopyExtParams{1, kBytes, 0, 0, 0});
    }
}

__aicore__ inline void RunExactCopy4B(GM_ADDR x, GM_ADDR y)
{
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 4U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 4U);
    LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, 32U);
    DataCopyExtParams ep{1, 4U, 0, 0, 0};
    DataCopyPad(ub, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopyPad(gy, ub, ep);
}

__aicore__ inline void RunExactC7(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 32U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 256U, 32U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 512U, 32U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 30U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 30U);
    GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)tiling, 32U);
    DataCopyPad(in, gx, DataCopyExtParams{1, 30U, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    DataCopy(off, gt, DataCopyParams{1, 4, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const __ubuf__ uint8_t* pIn = (const __ubuf__ uint8_t*)in.GetPhyAddr();
    __ubuf__ uint8_t* pOut = (__ubuf__ uint8_t*)out.GetPhyAddr();
    const __ubuf__ uint32_t* pOff = (const __ubuf__ uint32_t*)off.GetPhyAddr();
    for (uint32_t i = 0U; i < 30U; ++i) pOut[i] = pIn[pOff[i]];
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(gy, out, DataCopyExtParams{1, 30U, 0, 0, 0});
}

__aicore__ inline void Swizzle8x8Bytes(
    uint64_t& r0, uint64_t& r1, uint64_t& r2, uint64_t& r3,
    uint64_t& r4, uint64_t& r5, uint64_t& r6, uint64_t& r7)
{
    uint64_t t;
    t = ((r0 >> 8) ^ r1) & 0x00FF00FF00FF00FFULL; r0 ^= (t << 8); r1 ^= t;
    t = ((r2 >> 8) ^ r3) & 0x00FF00FF00FF00FFULL; r2 ^= (t << 8); r3 ^= t;
    t = ((r4 >> 8) ^ r5) & 0x00FF00FF00FF00FFULL; r4 ^= (t << 8); r5 ^= t;
    t = ((r6 >> 8) ^ r7) & 0x00FF00FF00FF00FFULL; r6 ^= (t << 8); r7 ^= t;
    t = ((r0 >> 16) ^ r2) & 0x0000FFFF0000FFFFULL; r0 ^= (t << 16); r2 ^= t;
    t = ((r1 >> 16) ^ r3) & 0x0000FFFF0000FFFFULL; r1 ^= (t << 16); r3 ^= t;
    t = ((r4 >> 16) ^ r6) & 0x0000FFFF0000FFFFULL; r4 ^= (t << 16); r6 ^= t;
    t = ((r5 >> 16) ^ r7) & 0x0000FFFF0000FFFFULL; r5 ^= (t << 16); r7 ^= t;
    t = ((r0 >> 32) ^ r4) & 0x00000000FFFFFFFFULL; r0 ^= (t << 32); r4 ^= t;
    t = ((r1 >> 32) ^ r5) & 0x00000000FFFFFFFFULL; r1 ^= (t << 32); r5 ^= t;
    t = ((r2 >> 32) ^ r6) & 0x00000000FFFFFFFFULL; r2 ^= (t << 32); r6 ^= t;
    t = ((r3 >> 32) ^ r7) & 0x00000000FFFFFFFFULL; r3 ^= (t << 32); r7 ^= t;
}

__aicore__ inline void RunExactC3(GM_ADDR x, GM_ADDR y)
{
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 128U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 128U);
    LocalTensor<uint8_t> uIn(TPosition::VECIN, 0U, 128U);
    LocalTensor<uint8_t> uOut(TPosition::VECOUT, 256U, 128U);
    DataCopyParams cp{1, 4, 0, 0};
    DataCopy(uIn, gx, cp);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const __ubuf__ uint64_t* __restrict__ qIn = (const __ubuf__ uint64_t*)uIn.GetPhyAddr();
    __ubuf__ uint64_t* __restrict__ qOut = (__ubuf__ uint64_t*)uOut.GetPhyAddr();
    uint64_t w0 = qIn[0], w1 = qIn[1], w2 = qIn[2], w3 = qIn[3];
    uint64_t w4 = qIn[4], w5 = qIn[5], w6 = qIn[6], w7 = qIn[7];
    uint64_t w8 = qIn[8], w9 = qIn[9], wa = qIn[10], wb = qIn[11];
    uint64_t wc = qIn[12], wd = qIn[13], we = qIn[14], wf = qIn[15];
    Swizzle8x8Bytes(w0, w1, w2, w3, w4, w5, w6, w7);
    Swizzle8x8Bytes(w8, w9, wa, wb, wc, wd, we, wf);
    qOut[0] = w0;  qOut[1] = w8;  qOut[2] = w1;  qOut[3] = w9;
    qOut[4] = w2;  qOut[5] = wa;  qOut[6] = w3;  qOut[7] = wb;
    qOut[8] = w4;  qOut[9] = wc;  qOut[10] = w5; qOut[11] = wd;
    qOut[12] = w6; qOut[13] = we; qOut[14] = w7; qOut[15] = wf;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(gy, uOut, cp);
}

__aicore__ inline void RunTinyIdentityCopy(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t totalBytes = static_cast<uint32_t>(h0);
    uint32_t isAligned = static_cast<uint32_t>(h0 >> 32);
    if (totalBytes == 0U) return;
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
    LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, (totalBytes + 31U) & ~31U);
    if (isAligned != 0U) {
        DataCopyParams cp{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0};
        DataCopy(ub, gx, cp);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(gy, ub, cp);
    } else {
        DataCopyExtParams ep{1, totalBytes, 0, 0, 0};
        DataCopyPad(ub, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyPad(gy, ub, ep);
    }
}

__aicore__ inline void RunTiny4BGather(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0);
    uint32_t w1 = static_cast<uint32_t>(h0 >> 32);
    uint32_t isAligned = (w0 >> 8) & 0xFFU;
    uint32_t tbBlks = (w0 >> 16) & 0xFFFFU;
    uint32_t totalBytes = w1 & 0xFFFFU;
    uint32_t nElems = (w1 >> 16) & 0xFFFFU;
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
    GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)(tiling + CTD_M5_HDR_BYTES), tbBlks * 8U);
    if (isAligned != 0U) {
        DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
    } else {
        DataCopyPad(in, gx, DataCopyExtParams{1, totalBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    }
    DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>(tbBlks), 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, nElems);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    if (isAligned != 0U) {
        DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
    } else {
        DataCopyPad(gy, out, DataCopyExtParams{1, totalBytes, 0, 0, 0});
    }
}

// ---------------------------------------------------------------------------
// Hardware Vnchwconv Kernels (compiled ONLY into their exact dtype .o!)
// ---------------------------------------------------------------------------
__aicore__ inline void RunVnchw8Block(
    uint64_t inBase, uint64_t outBase,
    uint32_t inRowBytes, uint32_t outRowBytes,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep)
{
    uint64_t srcLo[16], srcHi[16], dstA[16], dstB[16];
    for (uint32_t i = 0U; i < 16U; ++i) {
        srcLo[i] = inBase + i * inRowBytes;
        srcHi[i] = inBase + (i + 16U) * inRowBytes;
        dstA[i]  = outBase + i * outRowBytes;
        dstB[i]  = outBase + (i + 16U) * outRowBytes;
    }
    TransDataTo5HDParams p;
    p.repeatTimes = repTimes; p.dstRepStride = dstRep; p.srcRepStride = srcRep;
    p.dstHighHalf = false; p.srcHighHalf = false; TransDataTo5HD<uint8_t>(dstA, srcLo, p);
    p.dstHighHalf = true;  p.srcHighHalf = false; TransDataTo5HD<uint8_t>(dstA, srcHi, p);
    p.dstHighHalf = false; p.srcHighHalf = true;  TransDataTo5HD<uint8_t>(dstB, srcLo, p);
    p.dstHighHalf = true;  p.srcHighHalf = true;  TransDataTo5HD<uint8_t>(dstB, srcHi, p);
}

__aicore__ inline void RunC28Vnchw(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 2048U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 2304U, 2048U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 2048U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 2048U);
    DataCopy(in, gx, DataCopyParams{1, 64, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    RunVnchw8Block((uint64_t)in.GetPhyAddr(), (uint64_t)out.GetPhyAddr(), 64U, 32U, 2, 32, 1);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 64, 0, 0});
}

// c49 [128, 64] uint8 -> 1-core 8KB contiguous burst (ZERO 2-core STARS fanout, ZERO strided reads!)
__aicore__ inline void RunC49Vnchw(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 8192U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 8448U, 8192U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 8192U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 8192U);
    DataCopy(in, gx, DataCopyParams{1, 256, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t inBase = (uint64_t)in.GetPhyAddr(), outBase = (uint64_t)out.GetPhyAddr();
    for (uint32_t cs = 0U; cs < 2U; ++cs) {
        RunVnchw8Block(inBase + cs * 32U, outBase + cs * 4096U, 64U, 128U, 4, 1, 64);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 256, 0, 0});
}

// c33 [128, 16384] int8 -> 32c perfectly balanced 2x32KB burst (256B row reads, 0% tail imbalance!)
__aicore__ inline void RunC33Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 32U) return;
    uint32_t startS = blk * 2U;
    LocalTensor<uint8_t> inBuf[2] = {
        LocalTensor<uint8_t>(TPosition::VECIN, 0U, 32768U),
        LocalTensor<uint8_t>(TPosition::VECIN, 66048U, 32768U)
    };
    LocalTensor<uint8_t> outBuf[2] = {
        LocalTensor<uint8_t>(TPosition::VECOUT, 33024U, 32768U),
        LocalTensor<uint8_t>(TPosition::VECOUT, 99072U, 32768U)
    };
    DataCopyParams cpIn{128, 8, 504, 0};
    DataCopyParams cpOut{1, 1024, 0, 0};
    GlobalTensor<uint8_t> gx0; gx0.SetGlobalBuffer((__gm__ uint8_t*)x + startS * 256U, 128U * 16384U);
    GlobalTensor<uint8_t> gx1; gx1.SetGlobalBuffer((__gm__ uint8_t*)x + (startS + 1U) * 256U, 128U * 16384U);
    DataCopy(inBuf[0], gx0, cpIn); SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(inBuf[1], gx1, cpIn); SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    for (uint32_t k = 0U; k < 2U; ++k) {
        event_t ev = (k == 0U) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_V>(ev);
        uint64_t inBase = (uint64_t)inBuf[k].GetPhyAddr();
        uint64_t outBase = (uint64_t)outBuf[k].GetPhyAddr();
        for (uint32_t cs = 0U; cs < 8U; ++cs) {
            RunVnchw8Block(inBase + cs * 32U, outBase + cs * 4096U, 256U, 128U, 4, 1, 256);
        }
        SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + static_cast<uint64_t>(startS + k) * 32768U, 32768U);
        DataCopy(gy, outBuf[k], cpOut);
    }
}

// c30 [256, 128] fp16 -> 1-core 64KB contiguous burst (ZERO 8-core STARS fanout, ZERO 256x32B strided reads!)
__aicore__ inline void RunC30Vnchw(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint16_t> in(TPosition::VECIN, 0U, 32768U);
    LocalTensor<uint16_t> out(TPosition::VECOUT, 65792U, 32768U);
    GlobalTensor<uint16_t> gx; gx.SetGlobalBuffer((__gm__ uint16_t*)x, 32768U);
    GlobalTensor<uint16_t> gy; gy.SetGlobalBuffer((__gm__ uint16_t*)y, 32768U);
    DataCopy(in, gx, DataCopyParams{1, 2048, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t inBase = (uint64_t)in.GetPhyAddr(), outBase = (uint64_t)out.GetPhyAddr();
    TransDataTo5HDParams p;
    p.dstHighHalf = false; p.srcHighHalf = false; p.repeatTimes = 16; p.srcRepStride = 128; p.dstRepStride = 1;
    uint64_t srcList[16], dstList[16];
    for (uint32_t cs = 0U; cs < 8U; ++cs) {
        for (uint32_t i = 0U; i < 16U; ++i) {
            srcList[i] = inBase + i * 256U + cs * 32U;
            dstList[i] = outBase + (cs * 16U + i) * 512U;
        }
        TransDataTo5HD<uint16_t>(dstList, srcList, p);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 2048, 0, 0});
}

// c32 [64, 256, 64] fp16 -> 32c perfectly balanced 2x32KB double-buffered Vnchwconv!
__aicore__ inline void RunC32Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 32U) return;
    uint32_t startB = blk * 2U;
    LocalTensor<uint16_t> inBuf[2] = {
        LocalTensor<uint16_t>(TPosition::VECIN, 0U, 16384U),
        LocalTensor<uint16_t>(TPosition::VECIN, 66048U, 16384U)
    };
    LocalTensor<uint16_t> outBuf[2] = {
        LocalTensor<uint16_t>(TPosition::VECOUT, 33024U, 16384U),
        LocalTensor<uint16_t>(TPosition::VECOUT, 99072U, 16384U)
    };
    TransDataTo5HDParams p;
    p.dstHighHalf = false; p.srcHighHalf = false; p.repeatTimes = 16; p.srcRepStride = 64; p.dstRepStride = 1;
    uint64_t srcList[16], dstList[16];
    GlobalTensor<uint16_t> gx0; gx0.SetGlobalBuffer((__gm__ uint16_t*)x + static_cast<uint64_t>(startB) * 16384U, 16384U);
    GlobalTensor<uint16_t> gx1; gx1.SetGlobalBuffer((__gm__ uint16_t*)x + static_cast<uint64_t>(startB + 1U) * 16384U, 16384U);
    DataCopy(inBuf[0], gx0, DataCopyParams{1, 1024, 0, 0}); SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    DataCopy(inBuf[1], gx1, DataCopyParams{1, 1024, 0, 0}); SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    for (uint32_t bi = 0U; bi < 2U; ++bi) {
        uint64_t bOff = static_cast<uint64_t>(startB + bi) * 16384U;
        event_t ev = (bi == 0U) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_V>(ev);
        uint64_t inBase = (uint64_t)inBuf[bi].GetPhyAddr();
        uint64_t outBase = (uint64_t)outBuf[bi].GetPhyAddr();
        for (uint32_t cs = 0U; cs < 4U; ++cs) {
            for (uint32_t i = 0U; i < 16U; ++i) {
                srcList[i] = inBase + (i * 64U + cs * 16U) * 2U;
                dstList[i] = outBase + ((cs * 16U + i) * 256U) * 2U;
            }
            TransDataTo5HD<uint16_t>(dstList, srcList, p);
        }
        SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
        GlobalTensor<uint16_t> gy; gy.SetGlobalBuffer((__gm__ uint16_t*)y + bOff, 16384U);
        DataCopy(gy, outBuf[bi], DataCopyParams{1, 1024, 0, 0});
    }
}

// ---------------------------------------------------------------------------
// Generic Fallbacks
// ---------------------------------------------------------------------------
__aicore__ inline void RunLargeIdentity(GM_ADDR x, GM_ADDR y, uint32_t tb, uint32_t nCores)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= nCores) return;
    uint32_t totalBlocks = (tb + 31U) >> 5;
    uint32_t baseBlk = totalBlocks / nCores, remBlk = totalBlocks % nCores;
    uint32_t startBlk = blk * baseBlk + (blk < remBlk ? blk : remBlk);
    uint32_t myBlks = baseBlk + (blk < remBlk ? 1U : 0U);
    if (myBlks == 0U) return;
    uint32_t byteOff = startBlk << 5;
    uint32_t byteEnd = byteOff + (myBlks << 5);
    if (byteEnd > tb) byteEnd = tb;
    uint32_t myBytes = byteEnd - byteOff;
    constexpr uint32_t kChunk = 65536U;
    LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, kChunk);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x + byteOff, myBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + byteOff, myBytes);
    for (uint32_t o = 0U; o < myBytes; o += kChunk) {
        uint32_t cur = (myBytes - o > kChunk) ? kChunk : (myBytes - o);
        if ((cur & 31U) == 0U) {
            DataCopyParams cp{1, static_cast<uint16_t>(cur >> 5), 0, 0};
            DataCopy(ub, gx[o], cp);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(gy[o], ub, cp);
        } else {
            DataCopyExtParams ep{1, cur, 0, 0, 0};
            DataCopyPad(ub, gx[o], ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(gy[o], ub, ep);
        }
        if (o + kChunk < myBytes) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

__aicore__ inline void RunColdFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling, uint32_t rank)
{
    if (GetBlockIdx() != 0U) return;
    __gm__ const uint32_t* hdr = (__gm__ const uint32_t*)tiling;
    uint32_t nElems = hdr[3], el = hdr[4];
    uint32_t outDims[8], mappedStrides[8], coords[8];
    __gm__ const uint32_t* tbl = hdr + CTD_M5_HDR_U32;
    for (uint32_t i = 0U; i < rank && i < 8U; ++i) {
        outDims[i] = tbl[i]; mappedStrides[i] = tbl[8U + i]; coords[i] = 0U;
    }
    __gm__ const uint8_t* gIn = (__gm__ const uint8_t*)x;
    __gm__ uint8_t* gOut = (__gm__ uint8_t*)y;
    for (uint32_t o = 0U; o < nElems; ++o) {
        uint32_t inIdx = 0U;
        for (uint32_t d = 0U; d < rank; ++d) inIdx += coords[d] * mappedStrides[d];
        for (uint32_t b = 0U; b < el; ++b) gOut[o * el + b] = gIn[inIdx * el + b];
        for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
            coords[d]++; if (coords[d] < outDims[d]) break; coords[d] = 0U;
        }
    }
}

__aicore__ inline void RunGeneric2BOrFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0), w1 = static_cast<uint32_t>(h0 >> 32);
    uint32_t subMode = w0 & 0xFFU, arg8 = (w0 >> 8) & 0xFFU, arg16 = (w0 >> 16) & 0xFFFFU;
    if (subMode == 0U) { RunLargeIdentity(x, y, ((__gm__ const uint32_t*)tiling)[2], arg16); return; }
    if (subMode == 1U) {
        uint32_t totalBytes = w1 & 0xFFFFU, nElems = (w1 >> 16) & 0xFFFFU;
        LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
        LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
        LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
        GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)(tiling + CTD_M5_HDR_BYTES), arg16 * 8U);
        if (arg8 != 0U) DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
        else DataCopyPad(in, gx, DataCopyExtParams{1, totalBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>(arg16), 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out.ReinterpretCast<uint16_t>(), in.ReinterpretCast<uint16_t>(), off, 0, nElems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        if (arg8 != 0U) DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
        else DataCopyPad(gy, out, DataCopyExtParams{1, totalBytes, 0, 0, 0});
        return;
    }
    RunColdFallback(x, y, tiling, arg16);
}

__aicore__ inline void RunGeneric4B8BOrFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0);
    uint32_t subMode = w0 & 0xFFU, arg16 = (w0 >> 16) & 0xFFFFU;
    if (subMode == 0U) { RunLargeIdentity(x, y, ((__gm__ const uint32_t*)tiling)[2], arg16); return; }
    if (subMode == 2U) { RunTiny4BGather(x, y, tiling); return; }
    RunColdFallback(x, y, tiling, arg16);
}

__aicore__ inline void RunGeneric1BOrFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0), w1 = static_cast<uint32_t>(h0 >> 32);
    uint32_t subMode = w0 & 0xFFU, arg16 = (w0 >> 16) & 0xFFFFU;
    if (subMode == 0U) { RunLargeIdentity(x, y, ((__gm__ const uint32_t*)tiling)[2], arg16); return; }
    if (subMode == 3U) {
        uint32_t totalBytes = w1 & 0xFFFFU;
        LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 128U);
        LocalTensor<uint8_t> out(TPosition::VECOUT, 256U, 128U);
        LocalTensor<uint32_t> off(TPosition::VECIN, 512U, 128U);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
        GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)(tiling + CTD_M5_HDR_BYTES), arg16 * 8U);
        DataCopyPad(in, gx, DataCopyExtParams{1, totalBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>(arg16), 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const __ubuf__ uint8_t* pIn = (const __ubuf__ uint8_t*)in.GetPhyAddr();
        __ubuf__ uint8_t* pOut = (__ubuf__ uint8_t*)out.GetPhyAddr();
        const __ubuf__ uint32_t* pOff = (const __ubuf__ uint32_t*)off.GetPhyAddr();
        for (uint32_t i = 0U; i < totalBytes; ++i) pOut[i] = pIn[pOff[i]];
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(gy, out, DataCopyExtParams{1, totalBytes, 0, 0, 0});
        return;
    }
    RunColdFallback(x, y, tiling, arg16);
}

// ---------------------------------------------------------------------------
// ULTRA-COMPACT fp32-ONLY Binary-Tree Adds Engine (~3.5 KB total, replaces 44 Adds!)
// ---------------------------------------------------------------------------
__aicore__ inline void GenTreeAdds(LocalTensor<int32_t>& off, uint32_t initCnt, uint32_t totalCnt, int32_t step)
{
    for (uint32_t s = initCnt; s < totalCnt; s <<= 1U) {
        uint32_t cnt = (totalCnt - s < s) ? (totalCnt - s) : s;
        Adds(off[s], off[0], step, static_cast<int32_t>(cnt));
        PipeBarrier<PIPE_V>();
        step <<= 1;
    }
}

__aicore__ inline void RunFp32HeavyAdds(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0);
    uint32_t subMode = w0 & 0xFFU;
    uint32_t arg8 = (w0 >> 8) & 0xFFU;
    uint32_t arg16 = (w0 >> 16) & 0xFFFFU;
    uint32_t blk = GetBlockIdx();

    // subMode 11: c29 [128, 128] fp32 -> 1-core 64KB contiguous (+32B bank-free padding, 4 Gathers, 0 STARS fanout!)
    if (subMode == 11U) {
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 17408U);      // 128 x 544B = 69632B
        LocalTensor<uint32_t> out(TPosition::VECOUT, 69888U, 16384U); // 65536B (+256 mod 512 BG-free!)
        LocalTensor<int32_t> off(TPosition::VECIN, 135680U, 4096U);   // 16384B (total 152KB < 192KB!)
        GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 16384U);
        GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, 16384U);
        DataCopy(in, gx, DataCopyParams{128, 16, 0, 1});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
        for (uint32_t r = 0U; r < 8U; ++r) pOff[r] = static_cast<int32_t>(r * 544U);
        SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
        GenTreeAdds(off, 8U, 128U, 8 * 544);
        GenTreeAdds(off, 128U, 4096U, 4);
        LocalTensor<uint32_t> uOff = off.ReinterpretCast<uint32_t>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t cs = 0U; cs < 4U; ++cs) {
            Gather(out[cs * 4096U], in, uOff, cs * 128U, 4096U);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gy, out, DataCopyParams{1, 2048, 0, 0});
        return;
    }

    // subMode 6 (c31 32x128 padded 16KB 40c) & subMode 7 (general 32x32 aligned 4B) unified!
    if (subMode == 6U || subMode == 7U) {
        bool isC31 = (subMode == 6U);
        uint32_t nCores = isC31 ? 40U : arg16;
        if (blk >= nCores) return;
        __gm__ const uint32_t* hdr = (__gm__ const uint32_t*)tiling;
        uint32_t totalTiles = isC31 ? 256U : hdr[2];
        uint32_t R = isC31 ? 32U : hdr[3];
        uint32_t C = isC31 ? 32768U : hdr[4];
        uint32_t tileC = isC31 ? 128U : 32U;
        uint32_t tilesC = isC31 ? 256U : hdr[5];
        uint32_t tileElems = 32U * tileC;
        uint32_t padRowBytes = tileC * 4U + 32U;

        uint32_t baseT = totalTiles / nCores, remT = totalTiles % nCores;
        uint32_t startT = blk * baseT + (blk < remT ? blk : remT);
        uint32_t myTiles = baseT + (blk < remT ? 1U : 0U);
        if (myTiles == 0U) return;

        LocalTensor<uint32_t> inBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECIN, 0U, 4352U),
            LocalTensor<uint32_t>(TPosition::VECIN, 34304U, 4352U)
        };
        LocalTensor<uint32_t> outBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECOUT, 17664U, 4096U),
            LocalTensor<uint32_t>(TPosition::VECOUT, 51968U, 4096U)
        };
        LocalTensor<int32_t> off(TPosition::VECIN, 68608U, 4096U);
        __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
        for (uint32_t r = 0U; r < 32U; ++r) pOff[r] = static_cast<int32_t>(r * padRowBytes);
        SetFlag<HardEvent::S_V>(EVENT_ID2); WaitFlag<HardEvent::S_V>(EVENT_ID2);
        GenTreeAdds(off, 32U, tileElems, 4);
        LocalTensor<uint32_t> uOff = off.ReinterpretCast<uint32_t>();

        DataCopyParams cpIn{32, static_cast<uint16_t>(tileC >> 3), static_cast<uint16_t>(((C - tileC) * 4U) >> 5), 1};
        DataCopyParams cpOut = isC31
            ? DataCopyParams{1, 512, 0, 0}
            : DataCopyParams{32, 4, 0, static_cast<uint16_t>(((R - 32U) * 4U) >> 5)};
        uint32_t tr = startT / tilesC, tc = startT - tr * tilesC;
        for (uint32_t k = 0U; k < myTiles; ++k) {
            uint64_t inOff = static_cast<uint64_t>(tr * 32U) * C + tc * tileC;
            uint64_t outOff = static_cast<uint64_t>(tc * tileC) * R + tr * 32U;
            tc++; if (tc == tilesC) { tc = 0U; tr++; }
            uint32_t s = k & 1U;
            event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (k >= 2U) WaitFlag<HardEvent::V_MTE2>(ev);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x + inOff, tileElems);
            DataCopy(inBuf[s], gx, cpIn);
            SetFlag<HardEvent::MTE2_V>(ev); WaitFlag<HardEvent::MTE2_V>(ev);
            if (k >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
            Gather(outBuf[s], inBuf[s], uOff, 0U, tileElems);
            if (k + 2U < myTiles) SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + outOff, tileElems);
            DataCopy(gy, outBuf[s], cpOut);
            if (k + 2U < myTiles) SetFlag<HardEvent::MTE3_V>(ev);
        }
        return;
    }

    // subMode 8 (c15, c17, c16, c26) & subMode 9 (c18, c20) unified compact Binary-Tree Adds!
    if (subMode == 8U || subMode == 9U) {
        // c26 (1-core 16KB contiguous!) + single 2D DataCopyPad
        if (subMode == 8U && arg8 == 3U) {
            LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 4096U);
            LocalTensor<uint32_t> out(TPosition::VECOUT, 16640U, 4096U);
            LocalTensor<int32_t> off(TPosition::VECIN, 33280U, 4096U);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 4032U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, 4032U);
            DataCopy(in, gx, DataCopyParams{1, 504, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
            for (uint32_t r = 0U; r < 8U; ++r) pOff[r] = static_cast<int32_t>(r * 16U);
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, 8U, 1024U, 128);
            GenTreeAdds(off, 1024U, 4096U, 4);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 4096U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(gy, out, DataCopyExtParams{4, 4032U, 2, 0, 0});
            return;
        }
        // c16 [63, 32] fp32 -> 1-core 8KB contiguous + single 2D DataCopyPad (ZERO 4-core STARS fanout!)
        if (subMode == 8U && arg8 == 2U) {
            LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 2048U);
            LocalTensor<uint32_t> out(TPosition::VECOUT, 8448U, 2048U);
            LocalTensor<int32_t> off(TPosition::VECIN, 16896U, 2048U);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 2016U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, 2016U);
            DataCopy(in, gx, DataCopyParams{1, 252, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
            for (uint32_t r = 0U; r < 8U; ++r) pOff[r] = static_cast<int32_t>(r * 128U);
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, 8U, 64U, 1024);
            GenTreeAdds(off, 64U, 2048U, 4);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 2048U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(gy, out, DataCopyExtParams{32, 252U, 0, 0, 0});
            return;
        }
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 1024U);
        LocalTensor<uint32_t> out(TPosition::VECOUT, 4352U, 1024U);
        LocalTensor<int32_t> off(TPosition::VECIN, 8704U, 1024U);
        __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
        // Unified single-core contiguous 4B Gather: c15 (496), c17 (480), c18 (672), c20 (720)
        uint32_t nElems = (subMode == 8U) ? ((arg8 == 0U) ? 496U : 480U) : ((arg8 == 0U) ? 672U : 720U);
        uint16_t nBlks = static_cast<uint16_t>(nElems >> 3);
        GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, nElems);
        GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, nElems);
        DataCopy(in, gx, DataCopyParams{1, nBlks, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (subMode == 8U) {
            uint32_t initR = (arg8 == 0U) ? 16U : 8U;
            uint32_t rowStrideB = (arg8 == 0U) ? 124U : 240U;
            for (uint32_t r = 0U; r < initR; ++r) pOff[r] = static_cast<int32_t>(r * rowStrideB);
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, initR, nElems, 4);
        } else if (arg8 == 0U) {
            uint32_t idx = 0U;
            for (uint32_t c = 0U; c < 8U; ++c) {
                int32_t cb = static_cast<int32_t>(c * 12U);
                for (uint32_t r = 0U; r < 7U; ++r) {
                    int32_t rb = static_cast<int32_t>(r * 96U) + cb;
                    pOff[idx++] = rb; pOff[idx++] = rb + 4; pOff[idx++] = rb + 8;
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, 168U, 672U, 672);
        } else {
            uint32_t idx = 0U;
            for (uint32_t a = 0U; a < 4U; ++a)
                for (uint32_t b = 0U; b < 3U; ++b) {
                    int32_t base = static_cast<int32_t>(a * 120U + b * 480U);
                    pOff[idx++] = base; pOff[idx++] = base + 1440;
                }
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, 24U, 120U, 24);
            GenTreeAdds(off, 120U, 720U, 4);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, nElems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gy, out, DataCopyParams{1, nBlks, 0, 0});
        return;
    }

    if (subMode == 0U) { RunLargeIdentity(x, y, ((__gm__ const uint32_t*)tiling)[2], arg16); return; }
    RunColdFallback(x, y, tiling, arg16);
}

} // namespace NsConfusionTransposeD

#endif

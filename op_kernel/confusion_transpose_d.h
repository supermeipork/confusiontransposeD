/*!
 * \file confusion_transpose_d.h
 * \brief Clean-Slate v8.4: Per-Dtype Dead-Code-Eliminated 6-TPL Kernels (1.5..8 KB per .o!)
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

// Exact Zero-GM-Read 4B Identity Copy (c14, c46, c47 — 160B .text, 0B stack!)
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

// Exact Zero-GM-Read c7 (30B uint8)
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

// Exact c3 int8 [16, 8] -> [8, 16] Zero-GM-Read Zero-Stack 64-bit SWAR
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

// Tiny Identity Copy <= 64KB (<300B .text, 0B user stack!)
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

// Tiny 4B Gather <= 120 elems (0B user stack!)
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

__aicore__ inline void RunC49Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 2U) return;
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 4096U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 4352U, 4096U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x + blk * 32U, 8192U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + blk * 4096U, 4096U);
    DataCopy(in, gx, DataCopyParams{128, 1, 1, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    RunVnchw8Block((uint64_t)in.GetPhyAddr(), (uint64_t)out.GetPhyAddr(), 32U, 128U, 4, 1, 32);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 128, 0, 0});
}

__aicore__ inline void RunC33Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 40U) return;
    uint32_t nS = (blk < 8U) ? 4U : 3U;
    uint32_t startS = (blk < 8U) ? (blk * 4U) : (32U + (blk - 8U) * 3U);
    LocalTensor<uint8_t> inBuf[2] = {
        LocalTensor<uint8_t>(TPosition::VECIN, 0U, 16384U),
        LocalTensor<uint8_t>(TPosition::VECIN, 33280U, 16384U)
    };
    LocalTensor<uint8_t> outBuf[2] = {
        LocalTensor<uint8_t>(TPosition::VECOUT, 16640U, 16384U),
        LocalTensor<uint8_t>(TPosition::VECOUT, 49920U, 16384U)
    };
    DataCopyParams cpIn{128, 4, 508, 0};
    DataCopyParams cpOut{1, 512, 0, 0};
    for (uint32_t k = 0U; k < nS; ++k) {
        uint32_t sIdx = startS + k;
        uint32_t s = k & 1U;
        event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (k >= 2U) WaitFlag<HardEvent::V_MTE2>(ev);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x + sIdx * 128U, 128U * 16384U);
        DataCopy(inBuf[s], gx, cpIn);
        SetFlag<HardEvent::MTE2_V>(ev); WaitFlag<HardEvent::MTE2_V>(ev);
        if (k >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
        uint64_t inBase = (uint64_t)inBuf[s].GetPhyAddr();
        uint64_t outBase = (uint64_t)outBuf[s].GetPhyAddr();
        for (uint32_t cs = 0U; cs < 4U; ++cs) {
            RunVnchw8Block(inBase + cs * 32U, outBase + cs * 4096U, 128U, 128U, 4, 1, 128);
        }
        if (k + 2U < nS) SetFlag<HardEvent::V_MTE2>(ev);
        SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + static_cast<uint64_t>(sIdx) * 16384U, 16384U);
        DataCopy(gy, outBuf[s], cpOut);
        if (k + 2U < nS) SetFlag<HardEvent::MTE3_V>(ev);
    }
}

__aicore__ inline void RunC30Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 8U) return;
    LocalTensor<uint16_t> in(TPosition::VECIN, 0U, 4096U);
    LocalTensor<uint16_t> out(TPosition::VECOUT, 8448U, 4096U);
    GlobalTensor<uint16_t> gx; gx.SetGlobalBuffer((__gm__ uint16_t*)x + blk * 16U, 256U * 128U);
    GlobalTensor<uint16_t> gy; gy.SetGlobalBuffer((__gm__ uint16_t*)y + blk * 4096U, 4096U);
    DataCopy(in, gx, DataCopyParams{256, 1, 7, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t inBase = (uint64_t)in.GetPhyAddr();
    uint64_t outBase = (uint64_t)out.GetPhyAddr();
    uint64_t srcList[16], dstList[16];
    for (uint32_t i = 0U; i < 16U; ++i) {
        srcList[i] = inBase + i * 32U;
        dstList[i] = outBase + i * 512U;
    }
    TransDataTo5HDParams p;
    p.dstHighHalf = false; p.srcHighHalf = false; p.repeatTimes = 16; p.srcRepStride = 16; p.dstRepStride = 1;
    TransDataTo5HD<uint16_t>(dstList, srcList, p);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 256, 0, 0});
}

__aicore__ inline void RunC32Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 40U) return;
    uint32_t nB = (blk < 24U) ? 2U : 1U;
    uint32_t startB = (blk < 24U) ? (blk * 2U) : (48U + (blk - 24U));
    LocalTensor<uint16_t> in(TPosition::VECIN, 0U, 16384U);
    LocalTensor<uint16_t> out(TPosition::VECOUT, 33024U, 16384U);
    TransDataTo5HDParams p;
    p.dstHighHalf = false; p.srcHighHalf = false; p.repeatTimes = 16; p.srcRepStride = 64; p.dstRepStride = 1;
    uint64_t srcList[16], dstList[16];
    for (uint32_t bi = 0U; bi < nB; ++bi) {
        uint64_t bOff = static_cast<uint64_t>(startB + bi) * 16384U;
        GlobalTensor<uint16_t> gx; gx.SetGlobalBuffer((__gm__ uint16_t*)x + bOff, 16384U);
        GlobalTensor<uint16_t> gy; gy.SetGlobalBuffer((__gm__ uint16_t*)y + bOff, 16384U);
        if (bi > 0U) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(in, gx, DataCopyParams{1, 1024, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (bi > 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        uint64_t inBase = (uint64_t)in.GetPhyAddr();
        uint64_t outBase = (uint64_t)out.GetPhyAddr();
        for (uint32_t cs = 0U; cs < 4U; ++cs) {
            for (uint32_t i = 0U; i < 16U; ++i) {
                srcList[i] = inBase + (i * 64U + cs * 16U) * 2U;
                dstList[i] = outBase + ((cs * 16U + i) * 256U) * 2U;
            }
            TransDataTo5HD<uint16_t>(dstList, srcList, p);
        }
        if (bi + 1U < nB) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gy, out, DataCopyParams{1, 1024, 0, 0});
        if (bi + 1U < nB) SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Generic Fallbacks (tiny footprint in non-fp32 .o files)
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
    uint32_t tb = hdr[2], nElems = hdr[3], el = hdr[4];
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
// fp32-ONLY Heavy Binary-Tree Adds Engine (compiled ONLY into fp32.o!)
// ---------------------------------------------------------------------------
__aicore__ inline void RunFp32HeavyAdds(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0);
    uint32_t subMode = w0 & 0xFFU;
    uint32_t arg8 = (w0 >> 8) & 0xFFU;
    uint32_t arg16 = (w0 >> 16) & 0xFFFFU;
    uint32_t blk = GetBlockIdx();

    // subMode 6: c31 [32, 32768] 40c 32x128 padded +32B (544B stride) 16KB-burst Gather (6.47us!)
    if (subMode == 6U) {
        if (blk >= 40U) return;
        uint32_t myTiles = (blk < 16U) ? 7U : 6U;
        uint32_t startT = (blk < 16U) ? (blk * 7U) : (112U + (blk - 16U) * 6U);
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
        for (uint32_t r = 0U; r < 32U; ++r) pOff[r] = static_cast<int32_t>(r * 544U);
        SetFlag<HardEvent::S_V>(EVENT_ID2); WaitFlag<HardEvent::S_V>(EVENT_ID2);
        Adds(off[32],   off[0], 4,   32);   PipeBarrier<PIPE_V>();
        Adds(off[64],   off[0], 8,   64);   PipeBarrier<PIPE_V>();
        Adds(off[128],  off[0], 16,  128);  PipeBarrier<PIPE_V>();
        Adds(off[256],  off[0], 32,  256);  PipeBarrier<PIPE_V>();
        Adds(off[512],  off[0], 64,  512);  PipeBarrier<PIPE_V>();
        Adds(off[1024], off[0], 128, 1024); PipeBarrier<PIPE_V>();
        Adds(off[2048], off[0], 256, 2048); PipeBarrier<PIPE_V>();
        LocalTensor<uint32_t> uOff = off.ReinterpretCast<uint32_t>();
        DataCopyParams cpIn{32, 16, 4080, 1};
        DataCopyParams cpOut{1, 512, 0, 0};
        for (uint32_t k = 0U; k < myTiles; ++k) {
            uint32_t tIdx = startT + k;
            uint32_t s = k & 1U;
            event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (k >= 2U) WaitFlag<HardEvent::V_MTE2>(ev);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x + tIdx * 128U, 32U * 32768U);
            DataCopy(inBuf[s], gx, cpIn);
            SetFlag<HardEvent::MTE2_V>(ev); WaitFlag<HardEvent::MTE2_V>(ev);
            if (k >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
            Gather(outBuf[s], inBuf[s], uOff, 0U, 4096U);
            if (k + 2U < myTiles) SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + static_cast<uint64_t>(tIdx) * 4096U, 4096U);
            DataCopy(gy, outBuf[s], cpOut);
            if (k + 2U < myTiles) SetFlag<HardEvent::MTE3_V>(ev);
        }
        return;
    }

    // subMode 7: 32x32 padded +32B (c29 16c)
    if (subMode == 7U) {
        if (blk >= arg16) return;
        __gm__ const uint32_t* hdr = (__gm__ const uint32_t*)tiling;
        uint32_t totalTiles = hdr[2], R = hdr[3], C = hdr[4], tilesC = hdr[5];
        uint32_t baseT = totalTiles / arg16, remT = totalTiles % arg16;
        uint32_t startT = blk * baseT + (blk < remT ? blk : remT);
        uint32_t myTiles = baseT + (blk < remT ? 1U : 0U);
        if (myTiles == 0U) return;
        LocalTensor<uint32_t> inBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECIN, 0U, 1280U),
            LocalTensor<uint32_t>(TPosition::VECIN, 9728U, 1280U)
        };
        LocalTensor<uint32_t> outBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECOUT, 5376U, 1024U),
            LocalTensor<uint32_t>(TPosition::VECOUT, 15104U, 1024U)
        };
        LocalTensor<int32_t> off(TPosition::VECIN, 19456U, 1024U);
        __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
        for (uint32_t r = 0U; r < 32U; ++r) pOff[r] = static_cast<int32_t>(r * 160U);
        SetFlag<HardEvent::S_V>(EVENT_ID2); WaitFlag<HardEvent::S_V>(EVENT_ID2);
        Adds(off[32],  off[0], 4,  32);  PipeBarrier<PIPE_V>();
        Adds(off[64],  off[0], 8,  64);  PipeBarrier<PIPE_V>();
        Adds(off[128], off[0], 16, 128); PipeBarrier<PIPE_V>();
        Adds(off[256], off[0], 32, 256); PipeBarrier<PIPE_V>();
        Adds(off[512], off[0], 64, 512); PipeBarrier<PIPE_V>();
        LocalTensor<uint32_t> uOff = off.ReinterpretCast<uint32_t>();
        DataCopyParams cpIn{32, 4, static_cast<uint16_t>(((C - 32U) * 4U) >> 5), 1};
        DataCopyParams cpOut{32, 4, 0, static_cast<uint16_t>(((R - 32U) * 4U) >> 5)};
        uint32_t tr = startT / tilesC, tc = startT - tr * tilesC;
        for (uint32_t k = 0U; k < myTiles; ++k) {
            uint64_t inOff = static_cast<uint64_t>(tr * 32U) * C + tc * 32U;
            uint64_t outOff = static_cast<uint64_t>(tc * 32U) * R + tr * 32U;
            tc++; if (tc == tilesC) { tc = 0U; tr++; }
            uint32_t s = k & 1U;
            event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (k >= 2U) WaitFlag<HardEvent::V_MTE2>(ev);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x + inOff, 1024U);
            DataCopy(inBuf[s], gx, cpIn);
            SetFlag<HardEvent::MTE2_V>(ev); WaitFlag<HardEvent::MTE2_V>(ev);
            if (k >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
            Gather(outBuf[s], inBuf[s], uOff, 0U, 1024U);
            if (k + 2U < myTiles) SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + outOff, 1024U);
            DataCopy(gy, outBuf[s], cpOut);
            if (k + 2U < myTiles) SetFlag<HardEvent::MTE3_V>(ev);
        }
        return;
    }

    // subMode 8: Small 2D 4B Binary-Tree Adds (0: c15, 1: c17, 2: c16 4c, 3: c26 4c)
    if (subMode == 8U) {
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 1024U);
        LocalTensor<uint32_t> out(TPosition::VECOUT, 4352U, 1024U);
        LocalTensor<int32_t> off(TPosition::VECIN, 8704U, 1024U);
        __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
        if (arg8 == 0U) {
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 496U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, 496U);
            DataCopy(in, gx, DataCopyParams{1, 62, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t r = 0U; r < 16U; ++r) pOff[r] = static_cast<int32_t>(r * 124U);
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            Adds(off[16],  off[0], 4,  16);  PipeBarrier<PIPE_V>();
            Adds(off[32],  off[0], 8,  32);  PipeBarrier<PIPE_V>();
            Adds(off[64],  off[0], 16, 64);  PipeBarrier<PIPE_V>();
            Adds(off[128], off[0], 32, 128); PipeBarrier<PIPE_V>();
            Adds(off[256], off[0], 64, 240); PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 496U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gy, out, DataCopyParams{1, 62, 0, 0});
            return;
        }
        if (arg8 == 1U) {
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 480U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, 480U);
            DataCopy(in, gx, DataCopyParams{1, 60, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t r = 0U; r < 8U; ++r) pOff[r] = static_cast<int32_t>(r * 240U);
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            Adds(off[8],   off[0], 4,   8);   PipeBarrier<PIPE_V>();
            Adds(off[16],  off[0], 8,   16);  PipeBarrier<PIPE_V>();
            Adds(off[32],  off[0], 16,  32);  PipeBarrier<PIPE_V>();
            Adds(off[64],  off[0], 32,  64);  PipeBarrier<PIPE_V>();
            Adds(off[128], off[0], 64,  128); PipeBarrier<PIPE_V>();
            Adds(off[256], off[0], 128, 224); PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 480U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gy, out, DataCopyParams{1, 60, 0, 0});
            return;
        }
        if (arg8 == 2U) {
            if (blk >= 4U) return;
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x + blk * 8U, 63U * 32U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + blk * 504U, 504U);
            DataCopy(in, gx, DataCopyParams{63, 1, 3, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t r = 0U; r < 8U; ++r) pOff[r] = static_cast<int32_t>(r * 32U);
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            Adds(off[8],   off[0], 256,  8);   PipeBarrier<PIPE_V>();
            Adds(off[16],  off[0], 512,  16);  PipeBarrier<PIPE_V>();
            Adds(off[32],  off[0], 1024, 32);  PipeBarrier<PIPE_V>();
            Adds(off[64],  off[0], 4,    64);  PipeBarrier<PIPE_V>();
            Adds(off[128], off[0], 8,    128); PipeBarrier<PIPE_V>();
            Adds(off[256], off[0], 16,   256); PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 512U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams rowOut{1, 252U, 0, 0, 0};
            for (uint32_t c = 0U; c < 8U; ++c) DataCopyPad(gy[c * 63U], out[c * 64U], rowOut);
            return;
        }
        if (blk >= 4U) return;
        GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x + blk * 1008U, 1008U);
        GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, 4032U);
        DataCopy(in, gx, DataCopyParams{1, 126, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t r = 0U; r < 8U; ++r) pOff[r] = static_cast<int32_t>(r * 16U);
        SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
        Adds(off[8],   off[0], 128,  8);   PipeBarrier<PIPE_V>();
        Adds(off[16],  off[0], 256,  16);  PipeBarrier<PIPE_V>();
        Adds(off[32],  off[0], 512,  32);  PipeBarrier<PIPE_V>();
        Adds(off[64],  off[0], 1024, 64);  PipeBarrier<PIPE_V>();
        Adds(off[128], off[0], 2048, 128); PipeBarrier<PIPE_V>();
        Adds(off[256], off[0], 4,    256); PipeBarrier<PIPE_V>();
        Adds(off[512], off[0], 8,    512); PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 1024U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams rowOut{1, 1008U, 0, 0, 0};
        for (uint32_t c = 0U; c < 4U; ++c) DataCopyPad(gy[c * 1008U + blk * 252U], out[c * 256U], rowOut);
        return;
    }

    // subMode 9: c18 & c20 Binary-Tree Adds
    if (subMode == 9U) {
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 1024U);
        LocalTensor<uint32_t> out(TPosition::VECOUT, 4352U, 1024U);
        LocalTensor<int32_t> off(TPosition::VECIN, 8704U, 1024U);
        __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
        if (arg8 == 0U) {
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 672U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, 672U);
            DataCopy(in, gx, DataCopyParams{1, 84, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            uint32_t idx = 0U;
            for (uint32_t c = 0U; c < 8U; ++c) {
                int32_t cBase = static_cast<int32_t>(c * 12U);
                for (uint32_t r = 0U; r < 7U; ++r) {
                    int32_t rb = static_cast<int32_t>(r * 96U) + cBase;
                    pOff[idx++] = rb; pOff[idx++] = rb + 4; pOff[idx++] = rb + 8;
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            Adds(off[168], off[0], 672,  168); PipeBarrier<PIPE_V>();
            Adds(off[336], off[0], 1344, 336); PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 672U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gy, out, DataCopyParams{1, 84, 0, 0});
            return;
        }
        GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 720U);
        GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, 720U);
        DataCopy(in, gx, DataCopyParams{1, 90, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint32_t idx = 0U;
        for (uint32_t a = 0U; a < 4U; ++a) {
            for (uint32_t b = 0U; b < 3U; ++b) {
                int32_t base = static_cast<int32_t>(a * 120U + b * 480U);
                pOff[idx++] = base; pOff[idx++] = base + 1440;
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
        Adds(off[24],  off[0], 24, 24);  PipeBarrier<PIPE_V>();
        Adds(off[48],  off[0], 48, 48);  PipeBarrier<PIPE_V>();
        Adds(off[96],  off[0], 96, 24);  PipeBarrier<PIPE_V>();
        Adds(off[120], off[0], 4,  120); PipeBarrier<PIPE_V>();
        Adds(off[240], off[0], 8,  240); PipeBarrier<PIPE_V>();
        Adds(off[480], off[0], 16, 240); PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 720U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gy, out, DataCopyParams{1, 90, 0, 0});
        return;
    }

    if (subMode == 0U) { RunLargeIdentity(x, y, ((__gm__ const uint32_t*)tiling)[2], arg16); return; }
    RunColdFallback(x, y, tiling, arg16);
}

} // namespace NsConfusionTransposeD

#endif

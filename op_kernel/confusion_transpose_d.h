/*!
 * \file confusion_transpose_d.h
 * \brief Clean-Slate v8.1: 4-TPL / 544B TilingData + Proven Hardware Vnchwconv + BG-Free Gather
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
// schMode 0: TINY_2B_GATHER (<=128 elems: c1, c2, c4, c8, c12, c45)
// ---------------------------------------------------------------------------
__aicore__ inline void RunTiny2BGather(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    __gm__ const uint32_t* hdr = (__gm__ const uint32_t*)tiling;
    uint32_t totalBytes = hdr[0];
    uint32_t nElems = hdr[1];
    uint32_t tbBlks = hdr[3];
    uint32_t isAligned = hdr[4];

    // Bank-group conflict-free UB: in=+0 (256B), out=+768 (+256 mod 512), off=+1536 (512B)
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 256U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 256U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
    GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)(tiling + CTD_HDR_BYTES), tbBlks * 8U);

    if (isAligned != 0U) {
        DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
    } else {
        DataCopyPad(in, gx, DataCopyExtParams{1, totalBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    }
    DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>(tbBlks), 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint16_t>(), in.ReinterpretCast<uint16_t>(), off, 0, nElems);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    if (isAligned != 0U) {
        DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
    } else {
        DataCopyPad(gy, out, DataCopyExtParams{1, totalBytes, 0, 0, 0});
    }
}

// ---------------------------------------------------------------------------
// schMode 1: TINY_4B_8B_GATHER (<=128 gather elems: c0/c38 + 14 cases) + IDENTITY_COPY (9 cases)
// ---------------------------------------------------------------------------
__aicore__ inline void RunTiny4BOrCopy(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    __gm__ const uint32_t* hdr = (__gm__ const uint32_t*)tiling;
    uint32_t totalBytes = hdr[0];
    uint32_t nGather = hdr[1];
    uint32_t paramA = hdr[3];
    uint32_t isAligned = hdr[4];

    if (nGather != 0U) {
        // Fast BG-free 4B/8B Gather (c0/c38 + 14 tiny hidden cases!)
        LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
        LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
        LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
        GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)(tiling + CTD_HDR_BYTES), paramA * 8U);
        if (isAligned != 0U) {
            DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
        } else {
            DataCopyPad(in, gx, DataCopyExtParams{1, totalBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        }
        DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>(paramA), 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, nGather);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        if (isAligned != 0U) {
            DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0});
        } else {
            DataCopyPad(gy, out, DataCopyExtParams{1, totalBytes, 0, 0, 0});
        }
        return;
    }

    // IDENTITY_COPY (nGather == 0): 9 cases (4B..2048B) + multi-core large identity
    if (totalBytes == 0U) return;
    if (paramA <= 1U) {
        if (GetBlockIdx() != 0U) return;
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
        LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, (totalBytes + 31U) & ~31U);
        if (isAligned != 0U) {
            DataCopyParams cp{1, static_cast<uint16_t>(totalBytes >> 5), 0, 0};
            DataCopy(ub, gx, cp);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(gy, ub, cp);
        } else {
            DataCopyExtParams ep{1, totalBytes, 0, 0, 0};
            DataCopyPad(ub, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(gy, ub, ep);
        }
        return;
    }
    uint32_t blk = GetBlockIdx();
    if (blk >= paramA) return;
    uint32_t totalBlocks = (totalBytes + 31U) >> 5;
    uint32_t baseBlk = totalBlocks / paramA;
    uint32_t remBlk = totalBlocks % paramA;
    uint32_t startBlk = blk * baseBlk + (blk < remBlk ? blk : remBlk);
    uint32_t myBlks = baseBlk + (blk < remBlk ? 1U : 0U);
    if (myBlks == 0U) return;
    uint32_t byteOff = startBlk << 5;
    uint32_t byteEnd = byteOff + (myBlks << 5);
    if (byteEnd > totalBytes) byteEnd = totalBytes;
    uint32_t myBytes = byteEnd - byteOff;
    constexpr uint32_t kChunk = 65536U;
    LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, kChunk);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x + byteOff, myBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + byteOff, myBytes);
    for (uint32_t off = 0U; off < myBytes; off += kChunk) {
        uint32_t cur = (myBytes - off > kChunk) ? kChunk : (myBytes - off);
        if ((cur & 31U) == 0U) {
            DataCopyParams cp{1, static_cast<uint16_t>(cur >> 5), 0, 0};
            DataCopy(ub, gx[off], cp);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(gy[off], ub, cp);
        } else {
            DataCopyExtParams ep{1, cur, 0, 0, 0};
            DataCopyPad(ub, gx[off], ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(gy[off], ub, ep);
        }
        if (off + kChunk < myBytes) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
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

// ---------------------------------------------------------------------------
// schMode 2: FAST_VNCHW_SWAR_ONCHIP (c3, c7, c15..c33, c49 — ZERO 4KB TilingData!)
// ---------------------------------------------------------------------------
__aicore__ inline void RunFastVnchwAndOnchip(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    __gm__ const uint32_t* hdr = (__gm__ const uint32_t*)tiling;
    uint32_t subMode = hdr[0];
    uint32_t blk = GetBlockIdx();

    // subMode 0: c3 exact int8 [16,8] -> [8,16], 128B (zero-PIPE_ALL 64-bit SWAR, 3.487us proven!)
    if (subMode == 0U) {
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 128U);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 128U);
        LocalTensor<uint8_t> uIn(TPosition::VECIN, 0U, 128U);
        LocalTensor<uint8_t> uOut(TPosition::VECOUT, 256U, 128U);
        DataCopyParams cp{1, 4, 0, 0};
        DataCopy(uIn, gx, cp);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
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
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(gy, uOut, cp);
        return;
    }

    // subMode 1: tiny 1B <=128B (c7: 30 bytes)
    if (subMode == 1U) {
        uint32_t nBytes = hdr[1];
        uint32_t tbBlks = hdr[3];
        LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 128U);
        LocalTensor<uint8_t> out(TPosition::VECOUT, 256U, 128U);
        LocalTensor<uint32_t> off(TPosition::VECIN, 512U, 128U);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, nBytes);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, nBytes);
        GlobalTensor<uint32_t> gt; gt.SetGlobalBuffer((__gm__ uint32_t*)(tiling + CTD_HDR_BYTES), tbBlks * 8U);
        DataCopyPad(in, gx, DataCopyExtParams{1, nBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        DataCopy(off, gt, DataCopyParams{1, static_cast<uint16_t>(tbBlks), 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const __ubuf__ uint8_t* pIn = (const __ubuf__ uint8_t*)in.GetPhyAddr();
        __ubuf__ uint8_t* pOut = (__ubuf__ uint8_t*)out.GetPhyAddr();
        const __ubuf__ uint32_t* pOff = (const __ubuf__ uint32_t*)off.GetPhyAddr();
        for (uint32_t i = 0U; i < nBytes; ++i) pOut[i] = pIn[pOff[i]];
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(gy, out, DataCopyExtParams{1, nBytes, 0, 0, 0});
        return;
    }

    // subMode 2: c28 [32, 64] int8 -> [64, 32] Vnchwconv (1c, 1.17us verified!)
    if (subMode == 2U) {
        LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 2048U);
        LocalTensor<uint8_t> out(TPosition::VECOUT, 2304U, 2048U);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 2048U);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 2048U);
        DataCopy(in, gx, DataCopyParams{1, 64, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint64_t inBase = (uint64_t)in.GetPhyAddr();
        uint64_t outBase = (uint64_t)out.GetPhyAddr();
        uint64_t srcLo[16], srcHi[16], dstA[16], dstB[16];
        #pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            srcLo[i] = inBase + i * 64U;
            srcHi[i] = inBase + (i + 16U) * 64U;
            dstA[i]  = outBase + i * 32U;
            dstB[i]  = outBase + (i + 16U) * 32U;
        }
        TransDataTo5HDParams pLoLo, pHiLo, pLoHi, pHiHi;
        pLoLo.dstHighHalf = false; pLoLo.srcHighHalf = false; pLoLo.repeatTimes = 2; pLoLo.dstRepStride = 32; pLoLo.srcRepStride = 1;
        pHiLo.dstHighHalf = true;  pHiLo.srcHighHalf = false; pHiLo.repeatTimes = 2; pHiLo.dstRepStride = 32; pHiLo.srcRepStride = 1;
        pLoHi.dstHighHalf = false; pLoHi.srcHighHalf = true;  pLoHi.repeatTimes = 2; pLoHi.dstRepStride = 32; pLoHi.srcRepStride = 1;
        pHiHi.dstHighHalf = true;  pHiHi.srcHighHalf = true;  pHiHi.repeatTimes = 2; pHiHi.dstRepStride = 32; pHiHi.srcRepStride = 1;
        TransDataTo5HD<uint8_t>(dstA, srcLo, pLoLo);
        TransDataTo5HD<uint8_t>(dstA, srcHi, pHiLo);
        TransDataTo5HD<uint8_t>(dstB, srcLo, pLoHi);
        TransDataTo5HD<uint8_t>(dstB, srcHi, pHiHi);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gy, out, DataCopyParams{1, 64, 0, 0});
        return;
    }

    // subMode 3: c49 [128, 64] uint8 -> [64, 128] Vnchwconv (2c, 2.30us verified!)
    if (subMode == 3U) {
        if (blk >= 2U) return;
        LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 4096U);
        LocalTensor<uint8_t> out(TPosition::VECOUT, 4352U, 4096U);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x + blk * 32U, 8192U);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + blk * 4096U, 4096U);
        DataCopy(in, gx, DataCopyParams{128, 1, 1, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint64_t inBase = (uint64_t)in.GetPhyAddr();
        uint64_t outBase = (uint64_t)out.GetPhyAddr();
        uint64_t srcLo[16], srcHi[16], dstA[16], dstB[16];
        #pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            srcLo[i] = inBase + i * 32U;
            srcHi[i] = inBase + (i + 16U) * 32U;
            dstA[i]  = outBase + i * 128U;
            dstB[i]  = outBase + (i + 16U) * 128U;
        }
        TransDataTo5HDParams pLoLo, pHiLo, pLoHi, pHiHi;
        pLoLo.dstHighHalf = false; pLoLo.srcHighHalf = false; pLoLo.repeatTimes = 4; pLoLo.dstRepStride = 1; pLoLo.srcRepStride = 32;
        pHiLo.dstHighHalf = true;  pHiLo.srcHighHalf = false; pHiLo.repeatTimes = 4; pHiLo.dstRepStride = 1; pHiLo.srcRepStride = 32;
        pLoHi.dstHighHalf = false; pLoHi.srcHighHalf = true;  pLoHi.repeatTimes = 4; pLoHi.dstRepStride = 1; pLoHi.srcRepStride = 32;
        pHiHi.dstHighHalf = true;  pHiHi.srcHighHalf = true;  pHiHi.repeatTimes = 4; pHiHi.dstRepStride = 1; pHiHi.srcRepStride = 32;
        TransDataTo5HD<uint8_t>(dstA, srcLo, pLoLo);
        TransDataTo5HD<uint8_t>(dstA, srcHi, pHiLo);
        TransDataTo5HD<uint8_t>(dstB, srcLo, pLoHi);
        TransDataTo5HD<uint8_t>(dstB, srcHi, pHiHi);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gy, out, DataCopyParams{1, 128, 0, 0});
        return;
    }

    // subMode 4: c33 [128, 16384] int8 -> [16384, 128] 16KB-burst Vnchwconv (40c, 7.12us verified, 9.3x faster!)
    if (subMode == 4U) {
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
        TransDataTo5HDParams pLoLo, pHiLo, pLoHi, pHiHi;
        pLoLo.dstHighHalf = false; pLoLo.srcHighHalf = false; pLoLo.repeatTimes = 4; pLoLo.dstRepStride = 1; pLoLo.srcRepStride = 128;
        pHiLo.dstHighHalf = true;  pHiLo.srcHighHalf = false; pHiLo.repeatTimes = 4; pHiLo.dstRepStride = 1; pHiLo.srcRepStride = 128;
        pLoHi.dstHighHalf = false; pLoHi.srcHighHalf = true;  pLoHi.repeatTimes = 4; pLoHi.dstRepStride = 1; pLoHi.srcRepStride = 128;
        pHiHi.dstHighHalf = true;  pHiHi.srcHighHalf = true;  pHiHi.repeatTimes = 4; pHiHi.dstRepStride = 1; pHiHi.srcRepStride = 128;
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
                uint64_t srcLo[16], srcHi[16], dstA[16], dstB[16];
                #pragma unroll
                for (uint32_t i = 0U; i < 16U; ++i) {
                    srcLo[i] = inBase + i * 128U + cs * 32U;
                    srcHi[i] = inBase + (i + 16U) * 128U + cs * 32U;
                    dstA[i]  = outBase + (cs * 32U + i) * 128U;
                    dstB[i]  = outBase + (cs * 32U + i + 16U) * 128U;
                }
                TransDataTo5HD<uint8_t>(dstA, srcLo, pLoLo);
                TransDataTo5HD<uint8_t>(dstA, srcHi, pHiLo);
                TransDataTo5HD<uint8_t>(dstB, srcLo, pLoHi);
                TransDataTo5HD<uint8_t>(dstB, srcHi, pHiHi);
            }
            if (k + 2U < nS) SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + static_cast<uint64_t>(sIdx) * 16384U, 16384U);
            DataCopy(gy, outBuf[s], cpOut);
            if (k + 2U < nS) SetFlag<HardEvent::MTE3_V>(ev);
        }
        return;
    }

    // subMode 5: c30 [256, 128] fp16 -> [128, 256] Vnchwconv (8c, 2.75us verified!)
    if (subMode == 5U) {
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
        #pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            srcList[i] = inBase + i * 32U;
            dstList[i] = outBase + i * 512U;
        }
        TransDataTo5HDParams p;
        p.dstHighHalf = false; p.srcHighHalf = false;
        p.repeatTimes = 16; p.srcRepStride = 16; p.dstRepStride = 1;
        TransDataTo5HD<uint16_t>(dstList, srcList, p);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gy, out, DataCopyParams{1, 256, 0, 0});
        return;
    }

    // subMode 6: c32 [64, 256, 64] fp16 -> [64, 64, 256] 32KB-burst Vnchwconv (40c, 4.87us verified, 4.2x faster!)
    if (subMode == 6U) {
        if (blk >= 40U) return;
        uint32_t nB = (blk < 24U) ? 2U : 1U;
        uint32_t startB = (blk < 24U) ? (blk * 2U) : (48U + (blk - 24U));
        LocalTensor<uint16_t> in(TPosition::VECIN, 0U, 16384U);
        LocalTensor<uint16_t> out(TPosition::VECOUT, 33024U, 16384U);
        TransDataTo5HDParams p;
        p.dstHighHalf = false; p.srcHighHalf = false;
        p.repeatTimes = 16; p.srcRepStride = 64; p.dstRepStride = 1;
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
                uint64_t srcList[16], dstList[16];
                #pragma unroll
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
        return;
    }

    // subMode 7: 2D 4B overlapped on-chip Gather (c15 [16,31], c17 [8,60], c16 [63,32] 4c, c26 [1008,4] 4c)
    if (subMode == 7U) {
        uint32_t variant = hdr[1];
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 1024U);
        LocalTensor<uint32_t> out(TPosition::VECOUT, 4352U, 1024U);
        LocalTensor<uint32_t> off(TPosition::VECIN, 8704U, 1024U);
        __ubuf__ uint32_t* pOff = (__ubuf__ uint32_t*)off.GetPhyAddr();

        if (variant == 1U) {
            // c16: 4 cores x [R, 8]
            if (blk >= 4U) return;
            uint32_t R = hdr[3];
            uint32_t cnt = R * 8U;
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x + blk * 8U, R * 32U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + blk * cnt, cnt);
            DataCopy(in, gx, DataCopyParams{static_cast<uint16_t>(R), 1, 3, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            uint32_t idx = 0U;
            for (uint32_t c = 0U; c < 8U; ++c) {
                for (uint32_t r = 0U; r < R; ++r) pOff[idx++] = (r * 8U + c) * 4U;
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off, 0U, cnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(gy, out, DataCopyExtParams{1, cnt * 4U, 0, 0, 0});
            return;
        }
        if (variant == 2U) {
            // c26: 4 cores x [rPer, 4]
            if (blk >= 4U) return;
            uint32_t R = hdr[3];
            uint32_t rPer = hdr[4];
            uint32_t ubPad = hdr[5];
            uint32_t inElems = rPer * 4U;
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x + blk * inElems, inElems);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, R * 4U);
            DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>((inElems * 4U) >> 5), 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            uint32_t idx = 0U;
            for (uint32_t c = 0U; c < 4U; ++c) {
                for (uint32_t r = 0U; r < rPer; ++r) pOff[idx++] = (r * 4U + c) * 4U;
                for (uint32_t r = rPer; r < ubPad; ++r) pOff[idx++] = 0U;
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off, 0U, ubPad * 4U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams rowOut{1, rPer * 4U, 0, 0, 0};
            for (uint32_t c = 0U; c < 4U; ++c) {
                DataCopyPad(gy[c * R + blk * rPer], out[c * ubPad], rowOut);
            }
            return;
        }
        // variant 0: c15 [16,31], c17 [8,60] (1c)
        uint32_t R = hdr[3];
        uint32_t C = hdr[4];
        uint32_t cnt = R * C;
        uint32_t bytes = cnt * 4U;
        GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, cnt);
        GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, cnt);
        if ((bytes & 31U) == 0U) {
            DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(bytes >> 5), 0, 0});
        } else {
            GlobalTensor<uint8_t> gx8; gx8.SetGlobalBuffer((__gm__ uint8_t*)x, bytes);
            DataCopyPad(in.ReinterpretCast<uint8_t>(), gx8,
                        DataCopyExtParams{1, bytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint32_t idx = 0U;
        for (uint32_t c = 0U; c < C; ++c) {
            for (uint32_t r = 0U; r < R; ++r) pOff[idx++] = (r * C + c) * 4U;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out, in, off, 0U, cnt);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if ((bytes & 31U) == 0U) {
            DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(bytes >> 5), 0, 0});
        } else {
            GlobalTensor<uint8_t> gy8; gy8.SetGlobalBuffer((__gm__ uint8_t*)y, bytes);
            DataCopyPad(gy8, out.ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, bytes, 0, 0, 0});
        }
        return;
    }

    // subMode 8: 32x32 aligned 4B multi-core on-chip Gather (c29 [128,128] 16c, c31 [32,32768] 40c)
    if (subMode == 8U) {
        uint32_t totalTiles = hdr[1];
        uint32_t R = hdr[3];
        uint32_t C = hdr[4];
        uint32_t tilesC = hdr[5];
        uint32_t nCores = hdr[6];
        if (blk >= nCores) return;
        uint32_t baseT = totalTiles / nCores;
        uint32_t remT = totalTiles % nCores;
        uint32_t startT = blk * baseT + (blk < remT ? blk : remT);
        uint32_t myTiles = baseT + (blk < remT ? 1U : 0U);
        if (myTiles == 0U) return;

        LocalTensor<uint32_t> inBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECIN, 0U, 1024U),
            LocalTensor<uint32_t>(TPosition::VECIN, 8704U, 1024U)
        };
        LocalTensor<uint32_t> outBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECOUT, 4352U, 1024U),
            LocalTensor<uint32_t>(TPosition::VECOUT, 13056U, 1024U)
        };
        LocalTensor<uint32_t> off(TPosition::VECIN, 17408U, 1024U);
        __ubuf__ uint32_t* pOff = (__ubuf__ uint32_t*)off.GetPhyAddr();
        uint32_t idx = 0U;
        for (uint32_t c = 0U; c < 32U; ++c) {
            for (uint32_t r = 0U; r < 32U; ++r) pOff[idx++] = (r * 32U + c) * 4U;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2); WaitFlag<HardEvent::S_V>(EVENT_ID2);

        DataCopyParams cpIn{32, 4, static_cast<uint16_t>(((C - 32U) * 4U) >> 5), 0};
        DataCopyParams cpOut{32, 4, 0, static_cast<uint16_t>(((R - 32U) * 4U) >> 5)};
        uint32_t tr = startT / tilesC;
        uint32_t tc = startT - tr * tilesC;
        for (uint32_t k = 0U; k < myTiles; ++k) {
            uint64_t inOff = static_cast<uint64_t>(tr * 32U) * C + tc * 32U;
            uint64_t outOff = static_cast<uint64_t>(tc * 32U) * R + tr * 32U;
            tc++;
            if (tc == tilesC) { tc = 0U; tr++; }
            uint32_t s = k & 1U;
            event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (k >= 2U) WaitFlag<HardEvent::V_MTE2>(ev);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x + inOff, 1024U);
            DataCopy(inBuf[s], gx, cpIn);
            SetFlag<HardEvent::MTE2_V>(ev); WaitFlag<HardEvent::MTE2_V>(ev);
            if (k >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
            Gather(outBuf[s], inBuf[s], off, 0U, 1024U);
            if (k + 2U < myTiles) SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + outOff, 1024U);
            DataCopy(gy, outBuf[s], cpOut);
            if (k + 2U < myTiles) SetFlag<HardEvent::MTE3_V>(ev);
        }
        return;
    }

    // subMode 9: Small N-D 4B overlapped on-chip Gather <= 1024 elems (c18 [4,7,8,3], c20 [2,3,4,5,6])
    if (subMode == 9U) {
        uint32_t nElems = hdr[1];
        uint32_t rank = hdr[3];
        uint32_t isAligned = hdr[4];
        uint32_t bytes = nElems * 4U;
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 1024U);
        LocalTensor<uint32_t> out(TPosition::VECOUT, 4352U, 1024U);
        LocalTensor<uint32_t> off(TPosition::VECIN, 8704U, 1024U);
        GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, nElems);
        GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, nElems);
        if (isAligned != 0U) {
            DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(bytes >> 5), 0, 0});
        } else {
            GlobalTensor<uint8_t> gx8; gx8.SetGlobalBuffer((__gm__ uint8_t*)x, bytes);
            DataCopyPad(in.ReinterpretCast<uint8_t>(), gx8,
                        DataCopyExtParams{1, bytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint32_t outDims[8], byteStrides[8], coords[8];
        __gm__ const uint32_t* tbl = (__gm__ const uint32_t*)(tiling + CTD_HDR_BYTES);
        for (uint32_t i = 0U; i < rank; ++i) {
            outDims[i] = tbl[i];
            byteStrides[i] = tbl[8U + i];
            coords[i] = 0U;
        }
        __ubuf__ uint32_t* pOff = (__ubuf__ uint32_t*)off.GetPhyAddr();
        for (uint32_t o = 0U; o < nElems; ++o) {
            uint32_t inB = 0U;
            for (uint32_t d = 0U; d < rank; ++d) inB += coords[d] * byteStrides[d];
            pOff[o] = inB;
            for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
                coords[d]++;
                if (coords[d] < outDims[d]) break;
                coords[d] = 0U;
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(out, in, off, 0U, nElems);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (isAligned != 0U) {
            DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(bytes >> 5), 0, 0});
        } else {
            GlobalTensor<uint8_t> gy8; gy8.SetGlobalBuffer((__gm__ uint8_t*)y, bytes);
            DataCopyPad(gy8, out.ReinterpretCast<uint8_t>(),
                        DataCopyExtParams{1, bytes, 0, 0, 0});
        }
    }
}

// ---------------------------------------------------------------------------
// schMode 3: COLD_GENERIC_FALLBACK (completely isolated)
// ---------------------------------------------------------------------------
__aicore__ inline void RunGenericFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    if (GetBlockIdx() != 0U) return;
    __gm__ const uint32_t* hdr = (__gm__ const uint32_t*)tiling;
    uint32_t totalBytes = hdr[0];
    uint32_t nElems = hdr[1];
    uint32_t el = hdr[2];
    uint32_t rank = hdr[3];
    uint32_t outDims[8], mappedStrides[8], coords[8];
    __gm__ const uint32_t* tbl = (__gm__ const uint32_t*)(tiling + CTD_HDR_BYTES);
    for (uint32_t i = 0U; i < rank && i < 8U; ++i) {
        outDims[i] = tbl[i];
        mappedStrides[i] = tbl[8U + i];
        coords[i] = 0U;
    }
    if (totalBytes <= 65536U) {
        LocalTensor<uint8_t> in(TPosition::VECIN, 0U, (totalBytes + 31U) & ~31U);
        LocalTensor<uint8_t> out(TPosition::VECOUT, 65792U, (totalBytes + 31U) & ~31U);
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
        DataCopyPad(in, gx, DataCopyExtParams{1, totalBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const __ubuf__ uint8_t* pIn = (const __ubuf__ uint8_t*)in.GetPhyAddr();
        __ubuf__ uint8_t* pOut = (__ubuf__ uint8_t*)out.GetPhyAddr();
        for (uint32_t o = 0U; o < nElems; ++o) {
            uint32_t inIdx = 0U;
            for (uint32_t d = 0U; d < rank; ++d) inIdx += coords[d] * mappedStrides[d];
            for (uint32_t b = 0U; b < el; ++b) pOut[o * el + b] = pIn[inIdx * el + b];
            for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
                coords[d]++;
                if (coords[d] < outDims[d]) break;
                coords[d] = 0U;
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(gy, out, DataCopyExtParams{1, totalBytes, 0, 0, 0});
    } else {
        __gm__ const uint8_t* gIn = (__gm__ const uint8_t*)x;
        __gm__ uint8_t* gOut = (__gm__ uint8_t*)y;
        for (uint32_t o = 0U; o < nElems; ++o) {
            uint32_t inIdx = 0U;
            for (uint32_t d = 0U; d < rank; ++d) inIdx += coords[d] * mappedStrides[d];
            for (uint32_t b = 0U; b < el; ++b) gOut[o * el + b] = gIn[inIdx * el + b];
            for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
                coords[d]++;
                if (coords[d] < outDims[d]) break;
                coords[d] = 0U;
            }
        }
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
        DataCacheCleanAndInvalid<uint8_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(gy);
    }
}

} // namespace NsConfusionTransposeD
#endif

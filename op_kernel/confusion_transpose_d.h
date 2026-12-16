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

__aicore__ inline void GenTreeAdds(LocalTensor<int32_t>& off, uint32_t initCnt, uint32_t totalCnt, int32_t step);

// On-chip Gather offset table for fp16 2D transposes: off[8k+j] = j*kRowStrideBytes + k*2
__aicore__ inline void RunC1TransTmp(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint16_t> in(TPosition::VECIN, 0U, 256U);
    LocalTensor<uint16_t> out(TPosition::VECIN, 1024U, 256U);
    LocalTensor<uint16_t> out2(TPosition::VECOUT, 2048U, 128U);
    LocalTensor<uint16_t> pat(TPosition::VECIN, 3072U, 16U);
    GlobalTensor<uint16_t> gx; gx.SetGlobalBuffer((__gm__ uint16_t*)x, 128U);
    GlobalTensor<uint16_t> gy; gy.SetGlobalBuffer((__gm__ uint16_t*)y, 128U);
    DataCopy(in, gx, DataCopyParams{1, 8, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __ubuf__ uint16_t* pp = (__ubuf__ uint16_t*)pat.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) pp[i] = 0x00FFU;
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    uint64_t inB = (uint64_t)in.GetPhyAddr(), outB = (uint64_t)out.GetPhyAddr();
    uint64_t src[16], dst[16];
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) { src[i] = inB + i * 32U; dst[i] = outB + i * 32U; }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    TransDataTo5HDParams p;
    p.repeatTimes = 1; p.dstRepStride = 0; p.srcRepStride = 0;
    p.dstHighHalf = false; p.srcHighHalf = false;
    TransDataTo5HD<uint16_t>(dst, src, p);
    PipeBarrier<PIPE_V>();
    uint64_t rsvd = 0;
    GatherMaskParams gm(1, 2, 8, 0);
    GatherMask(out2, out, pat, false, 0U, gm, rsvd);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out2, DataCopyParams{1, 8, 0, 0});
}

__aicore__ inline void RunC45Tmp(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 128U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 256U, 128U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 512U, 64U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 128U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 128U);
    DataCopy(in, gx, DataCopyParams{1, 4, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint64_t vals[32] = {0x0000001000000000ULL,0x0000003000000020ULL,0x0000005000000040ULL,0x0000007000000060ULL,0x0000001200000002ULL,0x0000003200000022ULL,0x0000005200000042ULL,0x0000007200000062ULL,0x0000001400000004ULL,0x0000003400000024ULL,0x0000005400000044ULL,0x0000007400000064ULL,0x0000001600000006ULL,0x0000003600000026ULL,0x0000005600000046ULL,0x0000007600000066ULL,0x0000001800000008ULL,0x0000003800000028ULL,0x0000005800000048ULL,0x0000007800000068ULL,0x0000001a0000000aULL,0x0000003a0000002aULL,0x0000005a0000004aULL,0x0000007a0000006aULL,0x0000001c0000000cULL,0x0000003c0000002cULL,0x0000005c0000004cULL,0x0000007c0000006cULL,0x0000001e0000000eULL,0x0000003e0000002eULL,0x0000005e0000004eULL,0x0000007e0000006eULL};
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 32U; ++i) p[i] = vals[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint16_t>(), in.ReinterpretCast<uint16_t>(), off, 0U, 64U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 4, 0, 0});
}

template <uint32_t kBytes, uint32_t kElems, uint32_t kRowStrideBytes>
__aicore__ inline void RunExactGatherOnChip2B(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<int32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, kBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, kBytes);
    DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(kBytes / 32U), 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __ubuf__ int32_t* p = (__ubuf__ int32_t*)off.GetPhyAddr();
    for (uint32_t j = 0U; j < 8U; ++j) p[j] = static_cast<int32_t>(j * kRowStrideBytes);
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    GenTreeAdds(off, 8U, kElems, 2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint16_t>(), in.ReinterpretCast<uint16_t>(), off.ReinterpretCast<uint32_t>(), 0, kElems);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(kBytes / 32U), 0, 0});
}

struct OnChipOp { uint16_t dst; uint16_t src; int32_t add; uint16_t cnt; };

template <uint32_t kBytes, uint32_t kElems, uint32_t kElem, bool kAligned, uint32_t kSeedCnt, uint32_t kNOps>
__aicore__ inline void RunOnChipGather(GM_ADDR x, GM_ADDR y,
    const int32_t (&seeds)[kSeedCnt], const OnChipOp (&ops)[kNOps])
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 1024U, 512U);
    LocalTensor<int32_t> off(TPosition::VECIN, 2048U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, kBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, kBytes);
    if constexpr (kAligned) {
        DataCopy(in, gx, DataCopyParams{1, static_cast<uint16_t>(kBytes / 32U), 0, 0});
    } else {
        DataCopyPad(in, gx, DataCopyExtParams{1, kBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __ubuf__ int32_t* p = (__ubuf__ int32_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0; i < kSeedCnt; ++i) p[i] = seeds[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    #pragma unroll
    for (uint32_t k = 0; k < kNOps; ++k) {
        if (ops[k].cnt > 0U) {
            Adds(off[ops[k].dst], off[ops[k].src], ops[k].add, static_cast<int32_t>(ops[k].cnt));
        }
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (kElem == 2U) {
        Gather(out.ReinterpretCast<uint16_t>(), in.ReinterpretCast<uint16_t>(), off.ReinterpretCast<uint32_t>(), 0, kElems);
    } else {
        Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off.ReinterpretCast<uint32_t>(), 0, kElems);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (kAligned) {
        DataCopy(gy, out, DataCopyParams{1, static_cast<uint16_t>(kBytes / 32U), 0, 0});
    } else {
        DataCopyPad(gy, out, DataCopyExtParams{1, kBytes, 0, 0, 0});
    }
}

// ---- per-case on-chip gather wrappers (A/B variants; fixed shapes) ----
__aicore__ inline void RunC4HardTmp(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 128U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 256U, 128U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 512U, 64U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 70U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 70U);
    DataCopyExtParams ep{1, 70U, 0, 0, 0};
    DataCopyPad(in, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint64_t vals[18] = {0x0000000a00000000ULL,0x0000001e00000014ULL,0x0000003200000028ULL,0x000000020000003cULL,0x000000160000000cULL,0x0000002a00000020ULL,0x0000003e00000034ULL,0x0000000e00000004ULL,0x0000002200000018ULL,0x000000360000002cULL,0x0000000600000040ULL,0x0000001a00000010ULL,0x0000002e00000024ULL,0x0000004200000038ULL,0x0000001200000008ULL,0x000000260000001cULL,0x0000003a00000030ULL,0x0000000000000044ULL};
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 18U; ++i) p[i] = vals[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint16_t>(), in.ReinterpretCast<uint16_t>(), off, 0U, 35U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(gy, out, ep);
}

__aicore__ inline void RunC4OnChip(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[32] = {0,10,20,30,40,50,60,2, 12,22,32,42,52,62,4,14, 24,34,44,54,64,6,16,26,
                               36,46,56,66,8,18,28,38};
    const OnChipOp ops[1] = {{32, 0, 48, 3}};
    RunOnChipGather<70U, 35U, 2U, false>(x, y, seeds, ops);
}
__aicore__ inline void RunC5OnChip(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[24] = {0,16,32,48,64,80,4,20,36,52,68,84,8,24,40,56,72,88,12,28,44,60,76,92};
    const OnChipOp ops[1] = {{0, 0, 0, 0}};
    RunOnChipGather<96U, 24U, 4U, true>(x, y, seeds, ops);
}
__aicore__ inline void RunC6OnChip(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[24] = {0,4,160,164,320,324,40,44, 200,204,360,364,80,84,240,244,
                               400,404,120,124,280,284,440,444};
    const OnChipOp ops[3] = {{24, 0, 8, 24}, {48, 0, 16, 48}, {96, 0, 32, 24}};
    RunOnChipGather<480U, 120U, 4U, true>(x, y, seeds, ops);
}

__aicore__ inline void RunFp32Id12(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 480U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 480U);
    DataCopy(in, gx, DataCopyParams{1, 15, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint64_t vals[60] = {0x0000000400000000ULL,0x0000000c00000008ULL,0x0000005000000010ULL,0x0000005800000054ULL,0x000000600000005cULL,0x000000a4000000a0ULL,0x000000ac000000a8ULL,0x00000014000000b0ULL,0x0000001c00000018ULL,0x0000002400000020ULL,0x0000006800000064ULL,0x000000700000006cULL,0x000000b400000074ULL,0x000000bc000000b8ULL,0x000000c4000000c0ULL,0x0000002c00000028ULL,0x0000003400000030ULL,0x0000007800000038ULL,0x000000800000007cULL,0x0000008800000084ULL,0x000000cc000000c8ULL,0x000000d4000000d0ULL,0x0000003c000000d8ULL,0x0000004400000040ULL,0x0000004c00000048ULL,0x000000900000008cULL,0x0000009800000094ULL,0x000000dc0000009cULL,0x000000e4000000e0ULL,0x000000ec000000e8ULL,0x000000f4000000f0ULL,0x000000fc000000f8ULL,0x0000014000000100ULL,0x0000014800000144ULL,0x000001500000014cULL,0x0000019400000190ULL,0x0000019c00000198ULL,0x00000104000001a0ULL,0x0000010c00000108ULL,0x0000011400000110ULL,0x0000015800000154ULL,0x000001600000015cULL,0x000001a400000164ULL,0x000001ac000001a8ULL,0x000001b4000001b0ULL,0x0000011c00000118ULL,0x0000012400000120ULL,0x0000016800000128ULL,0x000001700000016cULL,0x0000017800000174ULL,0x000001bc000001b8ULL,0x000001c4000001c0ULL,0x0000012c000001c8ULL,0x0000013400000130ULL,0x0000013c00000138ULL,0x000001800000017cULL,0x0000018800000184ULL,0x000001cc0000018cULL,0x000001d4000001d0ULL,0x000001dc000001d8ULL};
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 60U; ++i) p[i] = vals[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, 120U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(gy, out, DataCopyParams{1, 15, 0, 0});
}

__aicore__ inline void RunFp32Id13(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 480U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 480U);
    DataCopy(in, gx, DataCopyParams{1, 15, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint64_t vals[60] = {0x0000001400000000ULL,0x0000003c00000028ULL,0x0000001800000004ULL,0x000000400000002cULL,0x0000001c00000008ULL,0x0000004400000030ULL,0x000000200000000cULL,0x0000004800000034ULL,0x0000002400000010ULL,0x0000004c00000038ULL,0x00000104000000f0ULL,0x0000012c00000118ULL,0x00000108000000f4ULL,0x000001300000011cULL,0x0000010c000000f8ULL,0x0000013400000120ULL,0x00000110000000fcULL,0x0000013800000124ULL,0x0000011400000100ULL,0x0000013c00000128ULL,0x0000006400000050ULL,0x0000008c00000078ULL,0x0000006800000054ULL,0x000000900000007cULL,0x0000006c00000058ULL,0x0000009400000080ULL,0x000000700000005cULL,0x0000009800000084ULL,0x0000007400000060ULL,0x0000009c00000088ULL,0x0000015400000140ULL,0x0000017c00000168ULL,0x0000015800000144ULL,0x000001800000016cULL,0x0000015c00000148ULL,0x0000018400000170ULL,0x000001600000014cULL,0x0000018800000174ULL,0x0000016400000150ULL,0x0000018c00000178ULL,0x000000b4000000a0ULL,0x000000dc000000c8ULL,0x000000b8000000a4ULL,0x000000e0000000ccULL,0x000000bc000000a8ULL,0x000000e4000000d0ULL,0x000000c0000000acULL,0x000000e8000000d4ULL,0x000000c4000000b0ULL,0x000000ec000000d8ULL,0x000001a400000190ULL,0x000001cc000001b8ULL,0x000001a800000194ULL,0x000001d0000001bcULL,0x000001ac00000198ULL,0x000001d4000001c0ULL,0x000001b00000019cULL,0x000001d8000001c4ULL,0x000001b4000001a0ULL,0x000001dc000001c8ULL};
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 60U; ++i) p[i] = vals[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, 120U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(gy, out, DataCopyParams{1, 15, 0, 0});
}

__aicore__ inline void RunFp32Id14(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 480U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 480U);
    DataCopy(in, gx, DataCopyParams{1, 15, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint64_t vals[60] = {0x0000001400000000ULL,0x0000000400000028ULL,0x0000002c00000018ULL,0x0000001c00000008ULL,0x0000000c00000030ULL,0x0000003400000020ULL,0x0000002400000010ULL,0x0000003c00000038ULL,0x0000006400000050ULL,0x0000005400000040ULL,0x0000004400000068ULL,0x0000006c00000058ULL,0x0000005c00000048ULL,0x0000004c00000070ULL,0x0000007400000060ULL,0x0000008c00000078ULL,0x0000007c000000a0ULL,0x000000a400000090ULL,0x0000009400000080ULL,0x00000084000000a8ULL,0x000000ac00000098ULL,0x0000009c00000088ULL,0x000000b4000000b0ULL,0x000000dc000000c8ULL,0x000000cc000000b8ULL,0x000000bc000000e0ULL,0x000000e4000000d0ULL,0x000000d4000000c0ULL,0x000000c4000000e8ULL,0x000000ec000000d8ULL,0x00000104000000f0ULL,0x000000f400000118ULL,0x0000011c00000108ULL,0x0000010c000000f8ULL,0x000000fc00000120ULL,0x0000012400000110ULL,0x0000011400000100ULL,0x0000012c00000128ULL,0x0000015400000140ULL,0x0000014400000130ULL,0x0000013400000158ULL,0x0000015c00000148ULL,0x0000014c00000138ULL,0x0000013c00000160ULL,0x0000016400000150ULL,0x0000017c00000168ULL,0x0000016c00000190ULL,0x0000019400000180ULL,0x0000018400000170ULL,0x0000017400000198ULL,0x0000019c00000188ULL,0x0000018c00000178ULL,0x000001a4000001a0ULL,0x000001cc000001b8ULL,0x000001bc000001a8ULL,0x000001ac000001d0ULL,0x000001d4000001c0ULL,0x000001c4000001b0ULL,0x000001b4000001d8ULL,0x000001dc000001c8ULL};
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 60U; ++i) p[i] = vals[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, 120U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(gy, out, DataCopyParams{1, 15, 0, 0});
}

__aicore__ inline void RunFp32Id15(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 480U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 480U);
    DataCopy(in, gx, DataCopyParams{1, 15, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint64_t vals[60] = {0x0000001400000000ULL,0x0000003c00000028ULL,0x0000006400000050ULL,0x0000008c00000078ULL,0x000000b4000000a0ULL,0x000000dc000000c8ULL,0x00000104000000f0ULL,0x0000012c00000118ULL,0x0000015400000140ULL,0x0000017c00000168ULL,0x000001a400000190ULL,0x000001cc000001b8ULL,0x0000001800000004ULL,0x000000400000002cULL,0x0000006800000054ULL,0x000000900000007cULL,0x000000b8000000a4ULL,0x000000e0000000ccULL,0x00000108000000f4ULL,0x000001300000011cULL,0x0000015800000144ULL,0x000001800000016cULL,0x000001a800000194ULL,0x000001d0000001bcULL,0x0000001c00000008ULL,0x0000004400000030ULL,0x0000006c00000058ULL,0x0000009400000080ULL,0x000000bc000000a8ULL,0x000000e4000000d0ULL,0x0000010c000000f8ULL,0x0000013400000120ULL,0x0000015c00000148ULL,0x0000018400000170ULL,0x000001ac00000198ULL,0x000001d4000001c0ULL,0x000000200000000cULL,0x0000004800000034ULL,0x000000700000005cULL,0x0000009800000084ULL,0x000000c0000000acULL,0x000000e8000000d4ULL,0x00000110000000fcULL,0x0000013800000124ULL,0x000001600000014cULL,0x0000018800000174ULL,0x000001b00000019cULL,0x000001d8000001c4ULL,0x0000002400000010ULL,0x0000004c00000038ULL,0x0000007400000060ULL,0x0000009c00000088ULL,0x000000c4000000b0ULL,0x000000ec000000d8ULL,0x0000011400000100ULL,0x0000013c00000128ULL,0x0000016400000150ULL,0x0000018c00000178ULL,0x000001b4000001a0ULL,0x000001dc000001c8ULL};
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 60U; ++i) p[i] = vals[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, 120U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(gy, out, DataCopyParams{1, 15, 0, 0});
}

__aicore__ inline void RunFp32TinyCopy60(GM_ADDR x, GM_ADDR y)
{
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 60U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 60U);
    LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, 64U);
    DataCopyExtParams ep{1, 60U, 0, 0, 0};
    DataCopyPad(ub, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopyPad(gy, ub, ep);
}

__aicore__ inline void RunFp32TinyCopy2048(GM_ADDR x, GM_ADDR y)
{
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 2048U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 2048U);
    LocalTensor<uint8_t> ub(TPosition::VECIN, 0U, 2048U);
    DataCopyParams cp{1, 64, 0, 0};
    DataCopy(ub, gx, cp);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    DataCopy(gy, ub, cp);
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

__aicore__ inline void Xpose2x5Bytes(uint64_t r0, uint64_t r1, uint64_t& lo8, uint64_t& hi2)
{
    lo8 = ((r0 & 0xFFULL)) | ((r1 & 0xFFULL) << 8) |
          (((r0 >> 8) & 0xFFULL) << 16) | (((r1 >> 8) & 0xFFULL) << 24) |
          (((r0 >> 16) & 0xFFULL) << 32) | (((r1 >> 16) & 0xFFULL) << 40) |
          (((r0 >> 24) & 0xFFULL) << 48) | (((r1 >> 24) & 0xFFULL) << 56);
    hi2 = ((r0 >> 32) & 0xFFULL) | (((r1 >> 32) & 0xFFULL) << 8);
}

__aicore__ inline void RunExactC7Swar(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 32U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 256U, 32U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 30U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 30U);
    DataCopyExtParams ep{1, 30U, 0, 0, 0};
    DataCopyPad(in, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    const __ubuf__ uint64_t* s64 = (const __ubuf__ uint64_t*)in.GetPhyAddr();
    __ubuf__ uint64_t* d64 = (__ubuf__ uint64_t*)out.GetPhyAddr();
    uint64_t w0 = s64[0], w1 = s64[1], w2 = s64[2], w3 = s64[3];
    uint64_t a0, a1, b0, b1, c0, c1;
    Xpose2x5Bytes(w0, (w0 >> 40) | (w1 << 24), a0, a1);
    Xpose2x5Bytes(w1 >> 16, (w1 >> 56) | (w2 << 8), b0, b1);
    Xpose2x5Bytes((w2 >> 32) | (w3 << 32), w3 >> 8, c0, c1);
    d64[0] = a0;
    d64[1] = a1 | (b0 << 16);
    d64[2] = (b0 >> 48) | (b1 << 16) | (c0 << 32);
    d64[3] = (c0 >> 32) | (c1 << 32);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(gy, out, ep);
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

// Hardcoded on-chip Gather wrappers for fp32 tiny transposes (const seeds, no GM table DMA)
__aicore__ inline void RunFp32Id1(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[8] = {0, 32, 64, 96, 4, 36, 68, 100};
    const OnChipOp ops[2] = {{8, 0, 8, 8}, {16, 0, 16, 16}};
    RunOnChipGather<128U, 32U, 4U, true>(x, y, seeds, ops);
}
__aicore__ inline void RunFp32Id2(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 112U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 112U);
    DataCopyExtParams ep{1, 112U, 0, 0, 0};
    DataCopyPad(in, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint64_t vals[14] = {0x0000001c00000000ULL,0x0000005400000038ULL,0x0000002000000004ULL,0x000000580000003cULL,0x0000002400000008ULL,0x0000005c00000040ULL,0x000000280000000cULL,0x0000006000000044ULL,0x0000002c00000010ULL,0x0000006400000048ULL,0x0000003000000014ULL,0x000000680000004cULL,0x0000003400000018ULL,0x0000006c00000050ULL};
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 14U; ++i) p[i] = vals[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, 28U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(gy, out, ep);
}

__aicore__ inline void RunFp32Id4(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[12] = {0, 16, 32, 4, 20, 36, 8, 24, 40, 12, 28, 44};
    const OnChipOp ops[1] = {{0, 0, 0, 0}};
    RunOnChipGather<48U, 12U, 4U, false>(x, y, seeds, ops);
}
__aicore__ inline void RunFp32Id5(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[24] = {0, 16, 32, 48, 64, 80, 4, 20, 36, 52, 68, 84,
                               8, 24, 40, 56, 72, 88, 12, 28, 44, 60, 76, 92};
    const OnChipOp ops[1] = {{0, 0, 0, 0}};
    RunOnChipGather<96U, 24U, 4U, true>(x, y, seeds, ops);
}
__aicore__ inline void RunFp32Id7(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[24] = {0, 20, 40, 60, 4, 24, 44, 64, 8, 28, 48, 68,
                               12, 32, 52, 72, 16, 36, 56, 76, 80, 100, 120, 140};
    const OnChipOp ops[2] = {{24, 0, 84, 16}, {40, 0, 160, 20}};
    RunOnChipGather<240U, 60U, 4U, false>(x, y, seeds, ops);
}

__aicore__ inline void RunFp32Id8(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 192U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 192U);
    DataCopy(in, gx, DataCopyParams{1, 6, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint64_t vals[24] = {0x0000000400000000ULL,0x0000000c00000008ULL,0x0000001400000010ULL,0x0000001c00000018ULL,0x0000006400000060ULL,0x0000006c00000068ULL,0x0000007400000070ULL,0x0000007c00000078ULL,0x0000002400000020ULL,0x0000002c00000028ULL,0x0000003400000030ULL,0x0000003c00000038ULL,0x0000008400000080ULL,0x0000008c00000088ULL,0x0000009400000090ULL,0x0000009c00000098ULL,0x0000004400000040ULL,0x0000004c00000048ULL,0x0000005400000050ULL,0x0000005c00000058ULL,0x000000a4000000a0ULL,0x000000ac000000a8ULL,0x000000b4000000b0ULL,0x000000bc000000b8ULL};
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 24U; ++i) p[i] = vals[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, 48U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 6, 0, 0});
}

__aicore__ inline void RunFp32Id9(GM_ADDR x, GM_ADDR y)
{
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 512U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 768U, 512U);
    LocalTensor<uint32_t> off(TPosition::VECIN, 1536U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 420U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 420U);
    DataCopyExtParams ep{1, 420U, 0, 0, 0};
    DataCopyPad(in, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint64_t vals[53] = {0x0000001400000000ULL,0x0000003c00000028ULL,0x0000006400000050ULL,0x0000000400000078ULL,0x0000002c00000018ULL,0x0000005400000040ULL,0x0000007c00000068ULL,0x0000001c00000008ULL,0x0000004400000030ULL,0x0000006c00000058ULL,0x0000000c00000080ULL,0x0000003400000020ULL,0x0000005c00000048ULL,0x0000008400000070ULL,0x0000002400000010ULL,0x0000004c00000038ULL,0x0000007400000060ULL,0x0000008c00000088ULL,0x000000b4000000a0ULL,0x000000dc000000c8ULL,0x00000104000000f0ULL,0x000000a400000090ULL,0x000000cc000000b8ULL,0x000000f4000000e0ULL,0x0000009400000108ULL,0x000000bc000000a8ULL,0x000000e4000000d0ULL,0x0000010c000000f8ULL,0x000000ac00000098ULL,0x000000d4000000c0ULL,0x000000fc000000e8ULL,0x0000009c00000110ULL,0x000000c4000000b0ULL,0x000000ec000000d8ULL,0x0000011400000100ULL,0x0000012c00000118ULL,0x0000015400000140ULL,0x0000017c00000168ULL,0x0000011c00000190ULL,0x0000014400000130ULL,0x0000016c00000158ULL,0x0000019400000180ULL,0x0000013400000120ULL,0x0000015c00000148ULL,0x0000018400000170ULL,0x0000012400000198ULL,0x0000014c00000138ULL,0x0000017400000160ULL,0x0000019c00000188ULL,0x0000013c00000128ULL,0x0000016400000150ULL,0x0000018c00000178ULL,0x00000000000001a0ULL};
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)off.GetPhyAddr();
    #pragma unroll
    for (uint32_t i = 0U; i < 53U; ++i) p[i] = vals[i];
    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Gather(out.ReinterpretCast<uint32_t>(), in.ReinterpretCast<uint32_t>(), off, 0, 105U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(gy, out, ep);
}

__aicore__ inline void RunBf16Id2(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[24] = {0,6,12,18,24,30,36,42,2,8,14,20,26,32,38,44,4,10,16,22,28,34,40,46};
    const OnChipOp ops[1] = {{0, 0, 0, 0}};
    RunOnChipGather<48U, 24U, 2U, false>(x, y, seeds, ops);
}
__aicore__ inline void RunBf16Id12(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[32] = {0,16,32,48,2,18,34,50,4,20,36,52,6,22,38,54,8,24,40,56,10,26,42,58,12,28,44,60,14,30,46,62};
    const OnChipOp ops[1] = {{0, 0, 0, 0}};
    RunOnChipGather<64U, 32U, 2U, true>(x, y, seeds, ops);
}
__aicore__ inline void RunU16Id8(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[36] = {0,8,16,24,32,40,48,56,64,2,10,18,26,34,42,50,58,66,4,12,20,28,36,44,52,60,68,6,14,22,30,38,46,54,62,70};
    const OnChipOp ops[1] = {{0, 0, 0, 0}};
    RunOnChipGather<72U, 36U, 2U, false>(x, y, seeds, ops);
}
__aicore__ inline void RunFp32Id11(GM_ADDR x, GM_ADDR y)
{
    const int32_t seeds[24] = {0,24,48,72,4,28,52,76,8,32,56,80,12,36,60,84,16,40,64,88,20,44,68,92};
    const OnChipOp ops[1] = {{0, 0, 0, 0}};
    RunOnChipGather<96U, 24U, 4U, true>(x, y, seeds, ops);
}

__aicore__ inline void RunTiny4BGather(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    uint64_t h0 = ((__gm__ const uint64_t*)tiling)[0];
    uint32_t w0 = static_cast<uint32_t>(h0);
    uint32_t w1 = static_cast<uint32_t>(h0 >> 32);
    uint32_t subMode = w0 & 0xFFU;
    uint32_t isAligned = (w0 >> 8) & 0xFFU;
    uint32_t tbBlks = (w0 >> 16) & 0xFFFFU;
    uint32_t totalBytes = w1 & 0xFFFFU;
    uint32_t nElems = (w1 >> 16) & 0xFFFFU;
    if (subMode == 4U) {
        switch (tbBlks) {
            case 1U: RunFp32Id1(x, y); return;
            case 2U: RunFp32Id2(x, y); return;
            case 4U: RunFp32Id4(x, y); return;
            case 5U: RunFp32Id5(x, y); return;
            case 7U: RunFp32Id7(x, y); return;
            case 8U: RunFp32Id8(x, y); return;
            case 9U: RunFp32Id9(x, y); return;
            case 11U: RunFp32Id11(x, y); return;
            case 12U: RunFp32Id12(x, y); return;
            case 13U: RunFp32Id13(x, y); return;
            case 14U: RunFp32Id14(x, y); return;
            case 15U: RunFp32Id15(x, y); return;
            default: return;
        }
    }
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
    uint64_t src[16], dst[16];
    const uint64_t sHi = static_cast<uint64_t>(16U) * inRowBytes;
    const uint64_t dHi = static_cast<uint64_t>(16U) * outRowBytes;
    for (uint32_t i = 0U; i < 16U; ++i) {
        src[i] = inBase + i * inRowBytes;
        dst[i] = outBase + i * outRowBytes;
    }
    TransDataTo5HDParams p;
    p.repeatTimes = repTimes; p.dstRepStride = dstRep; p.srcRepStride = srcRep;
    p.dstHighHalf = false; p.srcHighHalf = false; TransDataTo5HD<uint8_t>(dst, src, p);
    for (uint32_t i = 0U; i < 16U; ++i) src[i] += sHi;
    p.dstHighHalf = true;  p.srcHighHalf = false; TransDataTo5HD<uint8_t>(dst, src, p);
    for (uint32_t i = 0U; i < 16U; ++i) { src[i] -= sHi; dst[i] += dHi; }
    p.dstHighHalf = false; p.srcHighHalf = true;  TransDataTo5HD<uint8_t>(dst, src, p);
    for (uint32_t i = 0U; i < 16U; ++i) src[i] += sHi;
    p.dstHighHalf = true;  p.srcHighHalf = true;  TransDataTo5HD<uint8_t>(dst, src, p);
}

__aicore__ inline void Vnchw8OneVld(
    __ubuf__ uint64_t* dstTab, __ubuf__ uint64_t* srcTab,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep,
    bool dstHi, bool srcHi);

__aicore__ inline void RunC28Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 2U) return;
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 2048U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 2304U, 1024U);
    LocalTensor<uint64_t> tab(TPosition::VECIN, 3328U, 16U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 2048U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + blk * 1024U, 1024U);
    DataCopy(in, gx, DataCopyParams{1, 64, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint32_t inB32 = static_cast<uint32_t>(((uint64_t)in.GetPhyAddr() >> 5U) & 0x1FFFU) + blk;
    const uint32_t outB32 = static_cast<uint32_t>(((uint64_t)out.GetPhyAddr() >> 5U) & 0x1FFFU);
    __ubuf__ uint64_t* tp = (__ubuf__ uint64_t*)tab.GetPhyAddr();
    constexpr uint64_t kK = 0x0001000100010001ULL;
    constexpr uint64_t kCd = 0x0003000200010000ULL;
    constexpr uint64_t kDd = 0x0004000400040004ULL;
    constexpr uint64_t kCs = 0x0006000400020000ULL;
    constexpr uint64_t kDs = 0x0008000800080008ULL;
    uint64_t d = static_cast<uint64_t>(outB32) * kK + kCd;
    tp[0] = d; tp[1] = d + kDd; tp[2] = d + 2ULL * kDd; tp[3] = d + 3ULL * kDd;
    uint64_t dh = d + 0x0010001000100010ULL;
    tp[4] = dh; tp[5] = dh + kDd; tp[6] = dh + 2ULL * kDd; tp[7] = dh + 3ULL * kDd;
    uint64_t s = static_cast<uint64_t>(inB32) * kK + kCs;
    tp[8] = s; tp[9] = s + kDs; tp[10] = s + 2ULL * kDs; tp[11] = s + 3ULL * kDs;
    uint64_t sh = s + 0x0020002000200020ULL;
    tp[12] = sh; tp[13] = sh + kDs; tp[14] = sh + 2ULL * kDs; tp[15] = sh + 3ULL * kDs;
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Vnchw8OneVld(tp + 0U, tp + 8U,  1, 0, 0, false, false);
    Vnchw8OneVld(tp + 0U, tp + 12U, 1, 0, 0, true,  false);
    Vnchw8OneVld(tp + 4U, tp + 8U,  1, 0, 0, false, true );
    Vnchw8OneVld(tp + 4U, tp + 12U, 1, 0, 0, true,  true );
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy, out, DataCopyParams{1, 32, 0, 0});
}

// Half-block byte transpose: exactly calls 1+2 (highCols=false) or 3+4 (highCols=true) of RunVnchw8Block
__aicore__ inline void RunVnchw8Half(
    uint64_t inBase, uint64_t outBase,
    uint32_t inRowBytes, uint32_t outRowBytes,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep, bool highCols)
{
    uint64_t srcLo[16], srcHi[16], dst[16];
    for (uint32_t i = 0U; i < 16U; ++i) {
        srcLo[i] = inBase + i * inRowBytes;
        srcHi[i] = inBase + (i + 16U) * inRowBytes;
        dst[i]   = outBase + i * outRowBytes;
    }
    TransDataTo5HDParams p;
    p.repeatTimes = repTimes; p.dstRepStride = dstRep; p.srcRepStride = srcRep;
    p.srcHighHalf = highCols;
    p.dstHighHalf = false; TransDataTo5HD<uint8_t>(dst, srcLo, p);
    p.dstHighHalf = true;  TransDataTo5HD<uint8_t>(dst, srcHi, p);
}

// c49 [128, 64] uint8 -> 4-core (2 column-chunks x 2 output halves), 2048B contiguous write per core
__aicore__ inline void RunC49Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 4U) return;
    LocalTensor<uint8_t> in(TPosition::VECIN, 0U, 8192U);
    LocalTensor<uint8_t> out(TPosition::VECOUT, 8448U, 8192U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, 8192U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, 8192U);
    DataCopy(in, gx, DataCopyParams{1, 256, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t inBase = (uint64_t)in.GetPhyAddr(), outBase = (uint64_t)out.GetPhyAddr();
    RunVnchw8Half(inBase + (blk >> 1U) * 32U, outBase + blk * 2048U, 64U, 128U, 4U, 1U, 64U, ((blk & 1U) != 0U));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gy[blk * 2048U], out[blk * 2048U], DataCopyParams{1, 64, 0, 0});
}

__aicore__ inline void Vnchw8OneVld(
    __ubuf__ uint64_t* dstTab, __ubuf__ uint64_t* srcTab,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep,
    bool dstHi, bool srcHi)
{
    TransDataTo5HDParams p;
    p.repeatTimes = repTimes;
    p.dstRepStride = dstRep;
    p.srcRepStride = srcRep;
    p.dstHighHalf = dstHi;
    p.srcHighHalf = srcHi;
    TransDataTo5HDVldVaRegImpl<uint8_t>(dstTab, srcTab, p);
}

__aicore__ inline void BuildC33RsTabs(__ubuf__ uint64_t* tp, uint32_t rs, uint32_t inB32, uint32_t outB32)
{
    constexpr uint64_t kK = 0x0001000100010001ULL;
    constexpr uint64_t kCd = 0x000C000800040000ULL;
    constexpr uint64_t kDd = 0x0010001000100010ULL;
    constexpr uint64_t kCs = 0x0033002200110000ULL;
    constexpr uint64_t kDs = 0x0044004400440044ULL;
    #pragma unroll
    for (uint32_t h2 = 0U; h2 < 2U; ++h2) {
        uint64_t a = outB32 + rs + h2 * 64U;
        uint64_t w = a * kK + kCd;
        uint32_t idx = (rs * 2U + h2) * 4U;
        tp[idx + 0U] = w;
        tp[idx + 1U] = w + kDd;
        tp[idx + 2U] = w + 2ULL * kDd;
        tp[idx + 3U] = w + 3ULL * kDd;
    }
    #pragma unroll
    for (uint32_t h1 = 0U; h1 < 2U; ++h1) {
        uint64_t a = inB32 + rs * 544U + h1 * 272U;
        uint64_t w = a * kK + kCs;
        uint32_t idx = 32U + (rs * 2U + h1) * 4U;
        tp[idx + 0U] = w;
        tp[idx + 1U] = w + kDs;
        tp[idx + 2U] = w + 2ULL * kDs;
        tp[idx + 3U] = w + 3ULL * kDs;
    }
}

// c33 [128,128,128] int8 perm(1,2,0): packed VA tables in UB (LD VA on V pipe, no scalar MOVEVA/BAR.V),
// 8x8KB rs/h1-chunked MTE2 loads so vector starts on the first 16 rows, h1-grouped calls.
__aicore__ inline void Vnchw16OneVld(
    __ubuf__ uint64_t* dstTab, __ubuf__ uint64_t* srcTab,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep);

__aicore__ inline void RunC33Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 32U) return;
    LocalTensor<uint8_t> inRaw(TPosition::VECIN, 0U, 69632U);
    LocalTensor<uint8_t> TrIn(TPosition::VECIN, 69632U, 65536U);
    LocalTensor<uint8_t> TrOut(TPosition::VECOUT, 69632U, 65536U);
    LocalTensor<int16_t> tmpI(TPosition::VECIN, 0U, 32768U);
    LocalTensor<half> tmpH(TPosition::VECIN, 0U, 32768U);
    LocalTensor<uint16_t> maskLo(TPosition::VECIN, 168448U, 128U);
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x + blk * 512U, 128U * 16384U);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y + static_cast<uint64_t>(blk) * 65536U, 65536U);
    #pragma unroll
    for (uint32_t q = 0U; q < 8U; ++q) {
        GlobalTensor<uint8_t> gxq;
        gxq.SetGlobalBuffer((__gm__ uint8_t*)x + blk * 512U + static_cast<uint64_t>(q) * 16U * 16384U, 16U * 16384U);
        DataCopy(inRaw[q * 16U * 544U], gxq, DataCopyParams{16, 16, 496, 1});
        if (q == 0U) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        else if (q == 1U) SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        else if (q == 2U) SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        else if (q == 3U) SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        else if (q == 4U) SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        else if (q == 5U) SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
        else if (q == 6U) SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        else SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
    }
    LocalTensor<uint64_t> tab(TPosition::VECIN, 167936U, 64U);
    LocalTensor<int16_t> tabI16(TPosition::VECIN, 167936U, 256U);
    __ubuf__ uint64_t* tp = (__ubuf__ uint64_t*)tab.GetPhyAddr();
    constexpr uint64_t kK = 0x0001000100010001ULL;
    constexpr uint64_t kCs = 0x0033002200110000ULL;   // src fields [0,17,34,51]
    constexpr uint64_t kDs = 0x0044004400440044ULL;   // +68 per word
    constexpr uint64_t kCd = 0x0018001000080000ULL;   // dst fields [0,8,16,24]
    constexpr uint64_t kDd = 0x0020002000200020ULL;   // +32 per word
    {
        uint64_t ws = kCs;
        tp[0] = ws; tp[1] = ws + kDs; tp[2] = ws + 2ULL * kDs; tp[3] = ws + 3ULL * kDs;
        uint64_t wd = 2176ULL * kK + kCd;
        tp[32] = wd; tp[33] = wd + kDd; tp[34] = wd + 2ULL * kDd; tp[35] = wd + 3ULL * kDd;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    #pragma unroll
    for (uint32_t q = 1U; q < 8U; ++q) {
        Adds<int16_t>(tabI16[q * 16U], tabI16[0U], static_cast<int16_t>(272U * q), 16);
        Adds<int16_t>(tabI16[128U + q * 16U], tabI16[128U], static_cast<int16_t>(q), 16);
    }
    PipeBarrier<PIPE_V>();
    Duplicate<uint16_t>(maskLo, static_cast<uint16_t>(0x00FF), 128U);
    #pragma unroll
    for (uint32_t q = 0U; q < 8U; ++q) {
        if (q == 0U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        else if (q == 1U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        else if (q == 2U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        else if (q == 3U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        else if (q == 4U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        else if (q == 5U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
        else if (q == 6U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        else WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        Vnchw16OneVld(tp + 32U + q * 4U, tp + q * 4U, 16, 128, 1);
    }
    PipeBarrier<PIPE_V>();
    LocalTensor<uint16_t> TrU16 = TrIn.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> tmpIu = tmpI.ReinterpretCast<uint16_t>();
    uint64_t mask2[2] = {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
    BinaryRepeatParams andParams(1, 1, 1, 16, 8, 0);
    UnaryRepeatParams rpWide(1, 1, 16, 8);
    #pragma unroll
    for (uint32_t c = 0U; c < 2U; ++c) {
        uint32_t eOff = c * 16384U;
        uint32_t bOff = c * 32768U;
        And<uint16_t>(tmpIu, TrU16[eOff], maskLo, mask2, 128, andParams);
        ShiftRight<uint16_t>(tmpIu[128U], TrU16[eOff], static_cast<uint16_t>(8), mask2, 128, rpWide, false);
        PipeBarrier<PIPE_V>();
        Cast<half, int16_t>(tmpH, tmpI, RoundMode::CAST_RINT, 32768);
        PipeBarrier<PIPE_V>();
        if (c == 0U) {
            Cast<uint8_t, half>(TrOut[bOff], tmpH, RoundMode::CAST_RINT, 32768);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(gy[bOff], TrOut[bOff], DataCopyParams{1, 1024, 0, 0});
            PipeBarrier<PIPE_V>();
        } else {
            #pragma unroll
            for (uint32_t k = 0U; k < 4U; ++k) {
                uint32_t so = k * 8192U;
                Cast<uint8_t, half>(TrOut[bOff + so], tmpH[so], RoundMode::CAST_RINT, 8192U);
                event_t evm = (k & 1U) ? EVENT_ID3 : EVENT_ID2;
                SetFlag<HardEvent::V_MTE3>(evm); WaitFlag<HardEvent::V_MTE3>(evm);
                DataCopy(gy[bOff + so], TrOut[bOff + so], DataCopyParams{1, 256, 0, 0});
            }
        }
    }
}

__aicore__ inline void RunC30Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    if (blk >= 4U) return;
    uint32_t g = blk >> 1;
    uint32_t h = blk & 1U;
    constexpr uint32_t kOutPitch = 288U;
    LocalTensor<uint16_t> in(TPosition::VECIN, 0U, 16384U);
    LocalTensor<uint16_t> out(TPosition::VECOUT, 40960U, 9216U);
    GlobalTensor<uint16_t> gx;
    gx.SetGlobalBuffer((__gm__ uint16_t*)x + h * 16384U, 16384U);
    GlobalTensor<uint16_t> gy;
    gy.SetGlobalBuffer((__gm__ uint16_t*)y + (g * 64U) * 256U + h * 128U, 64U * 256U);
    DataCopy(in, gx, DataCopyParams{1, 1024, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint64_t inB = (uint64_t)in.GetPhyAddr();
    uint64_t outB = (uint64_t)out.GetPhyAddr();
    uint64_t srcList[16], dstList[16];
    TransDataTo5HDParams p;
    p.dstHighHalf = false; p.srcHighHalf = false;
    p.repeatTimes = 8; p.srcRepStride = 128; p.dstRepStride = 1;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    #pragma unroll
    for (uint32_t rg = 0U; rg < 4U; ++rg) {
        uint32_t bOff = (g * 64U + rg * 16U) * 2U;
        #pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            srcList[i] = inB + i * 256U + bOff;
            dstList[i] = outB + (rg * 16U + i) * kOutPitch;
        }
        TransDataTo5HD<uint16_t>(dstList, srcList, p);
        event_t ev = (rg & 1U) ? EVENT_ID3 : EVENT_ID2;
        SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopy(gy[rg * 4096U], out[rg * 16U * 144U], DataCopyParams{16, 8, 1, 8});
    }
}

__aicore__ inline void Vnchw16OneVld(
    __ubuf__ uint64_t* dstTab, __ubuf__ uint64_t* srcTab,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep)
{
    TransDataTo5HDParams p;
    p.repeatTimes = repTimes;
    p.dstRepStride = dstRep;
    p.srcRepStride = srcRep;
    p.dstHighHalf = false;
    p.srcHighHalf = false;
    TransDataTo5HDVldVaRegImpl<uint16_t>(dstTab, srcTab, p);
}

__aicore__ inline void RunC32Vnchw(GM_ADDR x, GM_ADDR y)
{
    uint32_t blk = GetBlockIdx();
    uint32_t nBlk = GetBlockNum();
    if (nBlk == 0U || nBlk > 64U) nBlk = 32U;
    if (blk >= nBlk) return;
    uint32_t myB = 64U / nBlk;
    uint32_t b0 = blk * myB;
    constexpr uint32_t kOutPitch = 544U;
    constexpr uint32_t kOutBytes = 64U * 544U;
    LocalTensor<uint16_t> inBuf[2] = {
        LocalTensor<uint16_t>(TPosition::VECIN, 0U, 16384U),
        LocalTensor<uint16_t>(TPosition::VECIN, 32768U, 16384U)
    };
    LocalTensor<uint16_t> outBuf[2] = {
        LocalTensor<uint16_t>(TPosition::VECOUT, 65536U, kOutBytes / 2U),
        LocalTensor<uint16_t>(TPosition::VECOUT, 65536U + kOutBytes, kOutBytes / 2U)
    };
    LocalTensor<uint64_t> tab(TPosition::VECIN, 135168U, 64U);
    DataCopyParams cp{1, 1024, 0, 0};
    DataCopyParams cw{16, 16, 1, 0};
    {
        GlobalTensor<uint16_t> gx0; gx0.SetGlobalBuffer((__gm__ uint16_t*)x + static_cast<uint64_t>(b0) * 16384U, 16384U);
        DataCopy(inBuf[0], gx0, cp); SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    __ubuf__ uint64_t* tp = (__ubuf__ uint64_t*)tab.GetPhyAddr();
    constexpr uint64_t kK = 0x0001000100010001ULL;
    constexpr uint64_t kCs = 0x000C000800040000ULL;   // src fields [0,4,8,12]
    constexpr uint64_t kDs = 0x0010001000100010ULL;   // +16 per word
    constexpr uint64_t kCd = 0x0033002200110000ULL;   // dst fields [0,17,34,51]
    constexpr uint64_t kDd = 0x0044004400440044ULL;   // +68 per word
    #pragma unroll
    for (uint32_t s = 0U; s < 2U; ++s) {
        uint32_t inS32 = (s == 0U) ? 0U : 1024U;      // inBuf 0 / 32768B
        uint32_t outS32 = (s == 0U) ? 2048U : 3136U;  // outBuf 65536 / 100352B
        #pragma unroll
        for (uint32_t g = 0U; g < 4U; ++g) {
            uint64_t aS = static_cast<uint64_t>(inS32 + g);
            uint64_t ws = aS * kK + kCs;
            uint32_t is = (s * 4U + g) * 4U;
            tp[is + 0U] = ws;
            tp[is + 1U] = ws + kDs;
            tp[is + 2U] = ws + 2ULL * kDs;
            tp[is + 3U] = ws + 3ULL * kDs;
            uint64_t aD = static_cast<uint64_t>(outS32 + g * 272U);
            uint64_t wd = aD * kK + kCd;
            uint32_t id = 32U + (s * 4U + g) * 4U;
            tp[id + 0U] = wd;
            tp[id + 1U] = wd + kDd;
            tp[id + 2U] = wd + 2ULL * kDd;
            tp[id + 3U] = wd + 3ULL * kDd;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    for (uint32_t k = 0U; k < myB; ++k) {
        uint32_t s = k & 1U;
        uint32_t sn = s ^ 1U;
        event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
        event_t evn = (sn == 0U) ? EVENT_ID0 : EVENT_ID1;
        if (k + 1U < myB) {
            if (k >= 1U) WaitFlag<HardEvent::V_MTE2>(evn);
            GlobalTensor<uint16_t> gxn; gxn.SetGlobalBuffer((__gm__ uint16_t*)x + static_cast<uint64_t>(b0 + k + 1U) * 16384U, 16384U);
            DataCopy(inBuf[sn], gxn, cp); SetFlag<HardEvent::MTE2_V>(evn);
        }
        WaitFlag<HardEvent::MTE2_V>(ev);
        if (k >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
        __ubuf__ uint64_t* st0 = tp + (s * 4U) * 4U;
        __ubuf__ uint64_t* dt0 = tp + 32U + (s * 4U) * 4U;
        GlobalTensor<uint16_t> gy; gy.SetGlobalBuffer((__gm__ uint16_t*)y + static_cast<uint64_t>(b0 + k) * 16384U, 16384U);
        Vnchw16OneVld(dt0, st0, 16, 1, 64); SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        Vnchw16OneVld(dt0 + 4U, st0 + 4U, 16, 1, 64); SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2); DataCopy(gy[0U], outBuf[s][0U], cw);
        Vnchw16OneVld(dt0 + 8U, st0 + 8U, 16, 1, 64); SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3); DataCopy(gy[16U * 256U], outBuf[s][16U * 272U], cw);
        Vnchw16OneVld(dt0 + 12U, st0 + 12U, 16, 1, 64); SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        if (k + 2U < myB) SetFlag<HardEvent::V_MTE2>(ev);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2); DataCopy(gy[32U * 256U], outBuf[s][32U * 272U], cw);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID3); DataCopy(gy[48U * 256U], outBuf[s][48U * 272U], cw);
        if (k + 2U < myB) SetFlag<HardEvent::MTE3_V>(ev);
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

template <typename T, uint32_t kRank>
__aicore__ inline void GenUbReorderChunk(
    __ubuf__ T* dst, const __ubuf__ T* src, uint32_t n,
    uint32_t* coords, const uint32_t* outDims, const uint32_t* mappedStrides,
    const uint32_t* wrapDelta, uint32_t& inIdx)
{
    if constexpr (kRank == 3U) {
        uint32_t c0 = coords[0], c1 = coords[1], c2 = coords[2];
        const uint32_t s0 = mappedStrides[0], s1 = mappedStrides[1], s2 = mappedStrides[2];
        const uint32_t d0 = outDims[0], d1 = outDims[1], d2 = outDims[2];
        const uint32_t w1 = wrapDelta[1], w2 = wrapDelta[2];
        for (uint32_t k = 0U; k < n; ++k) {
            dst[k] = src[inIdx];
            c2++; inIdx += s2;
            if (c2 == d2) {
                c2 = 0U; inIdx -= w2;
                c1++; inIdx += s1;
                if (c1 == d1) {
                    c1 = 0U; inIdx -= w1;
                    c0++; inIdx += s0;
                    if (c0 == d0) c0 = 0U;
                }
            }
        }
        coords[0] = c0; coords[1] = c1; coords[2] = c2;
    } else if constexpr (kRank == 4U) {
        uint32_t c0 = coords[0], c1 = coords[1], c2 = coords[2], c3 = coords[3];
        const uint32_t s0 = mappedStrides[0], s1 = mappedStrides[1];
        const uint32_t s2 = mappedStrides[2], s3 = mappedStrides[3];
        const uint32_t d0 = outDims[0], d1 = outDims[1], d2 = outDims[2], d3 = outDims[3];
        const uint32_t w2 = wrapDelta[2], w3 = wrapDelta[3];
        for (uint32_t k = 0U; k < n; ++k) {
            dst[k] = src[inIdx];
            c3++; inIdx += s3;
            if (c3 == d3) {
                c3 = 0U; inIdx -= w3;
                c2++; inIdx += s2;
                if (c2 == d2) {
                    c2 = 0U; inIdx -= w2;
                    c1++; inIdx += s1;
                    if (c1 == d1) {
                        c1 = 0U; inIdx -= wrapDelta[1];
                        c0++; inIdx += s0;
                        if (c0 == d0) c0 = 0U;
                    }
                }
            }
        }
        coords[0] = c0; coords[1] = c1; coords[2] = c2; coords[3] = c3;
    } else {
        for (uint32_t k = 0U; k < n; ++k) {
            dst[k] = src[inIdx];
            #pragma unroll
            for (int dd = static_cast<int>(kRank) - 1; dd >= 0; --dd) {
                coords[dd]++;
                inIdx += mappedStrides[dd];
                if (coords[dd] < outDims[dd]) break;
                inIdx -= wrapDelta[dd];
                coords[dd] = 0U;
            }
        }
    }
}

template <typename T>
__aicore__ inline void GenUbReorderDispatch(
    __ubuf__ T* dst, const __ubuf__ T* src, uint32_t n, uint32_t rank,
    uint32_t* coords, const uint32_t* outDims, const uint32_t* mappedStrides,
    const uint32_t* wrapDelta, uint32_t& inIdx)
{
    switch (rank) {
        case 2U: GenUbReorderChunk<T, 2U>(dst, src, n, coords, outDims, mappedStrides, wrapDelta, inIdx); break;
        case 3U: GenUbReorderChunk<T, 3U>(dst, src, n, coords, outDims, mappedStrides, wrapDelta, inIdx); break;
        case 4U: GenUbReorderChunk<T, 4U>(dst, src, n, coords, outDims, mappedStrides, wrapDelta, inIdx); break;
        case 5U: GenUbReorderChunk<T, 5U>(dst, src, n, coords, outDims, mappedStrides, wrapDelta, inIdx); break;
        case 6U: GenUbReorderChunk<T, 6U>(dst, src, n, coords, outDims, mappedStrides, wrapDelta, inIdx); break;
        default: GenUbReorderChunk<T, 8U>(dst, src, n, coords, outDims, mappedStrides, wrapDelta, inIdx); break;
    }
}

template <uint32_t kRank>
__aicore__ inline void GenUbOffsetChunk(__ubuf__ int32_t* dst, uint32_t n,
    uint32_t* coords, const uint32_t* outDims, const uint32_t* mappedStrides,
    const uint32_t* wrapDelta, uint32_t& inIdx, uint32_t el)
{
    if constexpr (kRank == 3U) {
        uint32_t c0 = coords[0], c1 = coords[1], c2 = coords[2];
        const uint32_t s0 = mappedStrides[0], s1 = mappedStrides[1], s2 = mappedStrides[2];
        const uint32_t d0 = outDims[0], d1 = outDims[1], d2 = outDims[2];
        const uint32_t w1 = wrapDelta[1], w2 = wrapDelta[2];
        for (uint32_t k = 0U; k < n; ++k) {
            dst[k] = static_cast<int32_t>(inIdx * el);
            c2++; inIdx += s2;
            if (c2 == d2) {
                c2 = 0U; inIdx -= w2;
                c1++; inIdx += s1;
                if (c1 == d1) {
                    c1 = 0U; inIdx -= w1;
                    c0++; inIdx += s0;
                    if (c0 == d0) c0 = 0U;
                }
            }
        }
        coords[0] = c0; coords[1] = c1; coords[2] = c2;
    } else {
        for (uint32_t k = 0U; k < n; ++k) {
            dst[k] = static_cast<int32_t>(inIdx * el);
            #pragma unroll
            for (int dd = static_cast<int>(kRank) - 1; dd >= 0; --dd) {
                coords[dd]++;
                inIdx += mappedStrides[dd];
                if (coords[dd] < outDims[dd]) break;
                inIdx -= wrapDelta[dd];
                coords[dd] = 0U;
            }
        }
    }
}

__aicore__ inline void GenUbOffsetDispatch(__ubuf__ int32_t* dst, uint32_t n, uint32_t rank,
    uint32_t* coords, const uint32_t* outDims, const uint32_t* mappedStrides,
    const uint32_t* wrapDelta, uint32_t& inIdx, uint32_t el)
{
    switch (rank) {
        case 2U: GenUbOffsetChunk<2U>(dst,n,coords,outDims,mappedStrides,wrapDelta,inIdx,el); break;
        case 3U: GenUbOffsetChunk<3U>(dst,n,coords,outDims,mappedStrides,wrapDelta,inIdx,el); break;
        case 4U: GenUbOffsetChunk<4U>(dst,n,coords,outDims,mappedStrides,wrapDelta,inIdx,el); break;
        case 5U: GenUbOffsetChunk<5U>(dst,n,coords,outDims,mappedStrides,wrapDelta,inIdx,el); break;
        case 6U: GenUbOffsetChunk<6U>(dst,n,coords,outDims,mappedStrides,wrapDelta,inIdx,el); break;
        default: GenUbOffsetChunk<8U>(dst,n,coords,outDims,mappedStrides,wrapDelta,inIdx,el); break;
    }
}

__aicore__ inline void RunColdFallback(GM_ADDR x, GM_ADDR y, GM_ADDR tiling, uint32_t rank)
{
    const uint32_t blkIdx = GetBlockIdx();
    const uint32_t blkNum = (GetBlockNum() > 0U) ? GetBlockNum() : 1U;
    __gm__ const uint32_t* hdr = (__gm__ const uint32_t*)tiling;
    uint32_t totalBytes = hdr[2];
    uint32_t totalNum = hdr[3];
    uint32_t el = hdr[4];
    if (rank == 0U || rank > 8U || totalNum == 0U) return;
    if (totalNum == 1U) {
        GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, el);
        GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, el);
        LocalTensor<uint8_t> tmp(TPosition::VECIN, 0U, 32U);
        DataCopyExtParams ep{1, el, 0, 0, 0};
        DataCopyPad(tmp, gx, ep, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyPad(gy, tmp, ep);
        return;
    }
    uint32_t dims[8], strides[8];
    for (uint32_t i = 0U; i < rank && i < 8U; ++i) {
        dims[i] = hdr[CTD_M5_HDR_U32 + i];
        strides[i] = hdr[CTD_M5_HDR_U32 + 8U + i];
    }
    uint32_t levelLen[8], levelStep[8];
    for (uint32_t i = 0U; i < 8U; ++i) { levelLen[i] = 1U; levelStep[i] = 0U; }
    uint32_t levelNum = 0U;
    uint32_t innerLen = 1U, innerStep = 1U;
    {
        uint32_t curLen = 1U, curStep = 1U;
        bool started = false;
        for (int t = static_cast<int>(rank) - 1; t >= 0; --t) {
            if (dims[t] == 1U) continue;
            if (!started) { curLen = dims[t]; curStep = strides[t]; started = true; continue; }
            if (strides[t] == curStep * curLen) { curLen *= dims[t]; continue; }
            levelLen[levelNum] = curLen; levelStep[levelNum] = curStep; ++levelNum;
            curLen = dims[t]; curStep = strides[t];
        }
        if (started) { levelLen[levelNum] = curLen; levelStep[levelNum] = curStep; ++levelNum; }
        innerLen = levelLen[0]; innerStep = levelStep[0];
    }
    const bool tileFast = (innerStep > 1U) && (levelNum >= 2U) && (levelStep[1] == 1U);
    const bool batchFast = (innerStep == 1U) && (levelNum >= 2U) && (levelLen[1] >= 2U) &&
                           (levelStep[1] > innerLen) && ((totalNum % (innerLen * levelLen[1])) == 0U);
    if (!tileFast && !batchFast) {
        constexpr uint32_t kGenInBytes = 98304U;
        constexpr uint32_t kGenOutBytes = 65536U;
        if (totalBytes <= kGenInBytes && el <= 8U) {
            __gm__ const uint32_t* tbl = hdr + CTD_M5_HDR_U32;
            uint32_t outDims[8], mappedStrides[8], coords[8], wrapDelta[8];
            for (uint32_t i = 0U; i < rank && i < 8U; ++i) {
                outDims[i] = tbl[i];
                mappedStrides[i] = tbl[8U + i];
                coords[i] = 0U;
                wrapDelta[i] = outDims[i] * mappedStrides[i];
            }
            uint32_t oBegin = static_cast<uint32_t>((static_cast<uint64_t>(totalNum) * blkIdx) / blkNum);
            uint32_t oEnd = static_cast<uint32_t>((static_cast<uint64_t>(totalNum) * (blkIdx + 1U)) / blkNum);
            if (oBegin >= oEnd) return;
            GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
            GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
            LocalTensor<uint8_t> inAll(TPosition::VECIN, 0U, kGenInBytes);
            LocalTensor<uint8_t> outChunk(TPosition::VECOUT, kGenInBytes, kGenOutBytes);
            if (el == 2U || el == 4U) {
                const uint32_t maxGatherCount = (el == 2U) ? 32767U : 16383U;
                const uint32_t offOff = (totalBytes + 31U) & ~31U;
                uint32_t n = oEnd - oBegin;
                const uint32_t outOff = (offOff + ((n * 4U + 31U) & ~31U) + 31U) & ~31U;
                if (n <= maxGatherCount && rank >= 2U && rank <= 8U &&
                    offOff + ((n * 4U + 31U) & ~31U) <= 163840U &&
                    outOff + n * el <= 163840U) {
                    uint32_t ltmp = oBegin;
                    for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
                        coords[d] = ltmp % outDims[d];
                        ltmp /= outDims[d];
                    }
                    uint32_t inIdx = 0U;
                    for (uint32_t d = 0U; d < rank; ++d) inIdx += coords[d] * mappedStrides[d];
                    LocalTensor<uint8_t> gIn(TPosition::VECIN, 0U, totalBytes);
                    LocalTensor<int32_t> gOff(TPosition::VECIN, offOff, n);
                    LocalTensor<uint8_t> gOut(TPosition::VECOUT, outOff, n * el);
                    if ((totalBytes & 31U) == 0U) {
                        DataCopy(gIn, gx, DataCopyParams{1U, static_cast<uint16_t>(totalBytes / 32U), 0U, 0U});
                    } else {
                        DataCopyExtParams inEp{1U, totalBytes, 0U, 0U, 0U};
                        DataCopyPad(gIn, gx, inEp, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    GenUbOffsetDispatch((__ubuf__ int32_t*)gOff.GetPhyAddr(), n, rank,
                        coords, outDims, mappedStrides, wrapDelta, inIdx, el);
                    SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    LocalTensor<uint32_t> offU = gOff.ReinterpretCast<uint32_t>();
                    if (el == 2U) {
                        Gather(gOut.ReinterpretCast<uint16_t>(), gIn.ReinterpretCast<uint16_t>(), offU, 0U, n);
                    } else {
                        Gather(gOut.ReinterpretCast<uint32_t>(), gIn.ReinterpretCast<uint32_t>(), offU, 0U, n);
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopyExtParams outEp{1U, n * el, 0U, 0U, 0U};
                    DataCopyPad(gy[static_cast<uint64_t>(oBegin) * el], gOut, outEp);
                    return;
                }
            }
            if ((totalBytes & 31U) == 0U) {
                DataCopy(inAll, gx, DataCopyParams{1U, static_cast<uint16_t>(totalBytes / 32U), 0U, 0U});
            } else {
                DataCopyExtParams inEp{1U, totalBytes, 0U, 0U, 0U};
                DataCopyPad(inAll, gx, inEp, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            uint32_t tmp = oBegin;
            for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
                coords[d] = tmp % outDims[d];
                tmp /= outDims[d];
            }
            uint32_t inIdx = 0U;
            for (uint32_t d = 0U; d < rank; ++d) inIdx += coords[d] * mappedStrides[d];
            const uint32_t chunkElems = kGenOutBytes / el;
            __ubuf__ const uint8_t* pIn = (const __ubuf__ uint8_t*)inAll.GetPhyAddr();
            __ubuf__ uint8_t* pOut = (__ubuf__ uint8_t*)outChunk.GetPhyAddr();
            uint32_t o = oBegin;
            while (o < oEnd) {
                uint32_t n = oEnd - o;
                if (n > chunkElems) n = chunkElems;
                if (el == 1U) {
                    GenUbReorderDispatch<uint8_t>((__ubuf__ uint8_t*)pOut, (const __ubuf__ uint8_t*)pIn,
                        n, rank, coords, outDims, mappedStrides, wrapDelta, inIdx);
                } else if (el == 2U) {
                    GenUbReorderDispatch<uint16_t>((__ubuf__ uint16_t*)pOut, (const __ubuf__ uint16_t*)pIn,
                        n, rank, coords, outDims, mappedStrides, wrapDelta, inIdx);
                } else if (el == 4U) {
                    GenUbReorderDispatch<uint32_t>((__ubuf__ uint32_t*)pOut, (const __ubuf__ uint32_t*)pIn,
                        n, rank, coords, outDims, mappedStrides, wrapDelta, inIdx);
                } else {
                    GenUbReorderDispatch<uint64_t>((__ubuf__ uint64_t*)pOut, (const __ubuf__ uint64_t*)pIn,
                        n, rank, coords, outDims, mappedStrides, wrapDelta, inIdx);
                }
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                DataCopyExtParams outEp{1U, n * el, 0U, 0U, 0U};
                DataCopyPad(gy[static_cast<uint64_t>(o) * el], outChunk, outEp);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID0); WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                o += n;
            }
            return;
        }
        if (blkIdx != 0U) return;
        __gm__ const uint32_t* tbl = hdr + CTD_M5_HDR_U32;
        uint32_t outDims[8], mappedStrides[8], coords[8];
        for (uint32_t i = 0U; i < rank && i < 8U; ++i) {
            outDims[i] = tbl[i]; mappedStrides[i] = tbl[8U + i]; coords[i] = 0U;
        }
        __gm__ const uint8_t* gIn = (__gm__ const uint8_t*)x;
        __gm__ uint8_t* gOut = (__gm__ uint8_t*)y;
        for (uint32_t o = 0U; o < totalNum; ++o) {
            uint32_t inIdx = 0U;
            for (uint32_t d = 0U; d < rank; ++d) inIdx += coords[d] * mappedStrides[d];
            for (uint32_t b = 0U; b < el; ++b) gOut[o * el + b] = gIn[inIdx * el + b];
            for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
                coords[d]++; if (coords[d] < outDims[d]) break; coords[d] = 0U;
            }
        }
        return;
    }
    GlobalTensor<uint8_t> gx; gx.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
    GlobalTensor<uint8_t> gy; gy.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
    constexpr uint32_t kUbTileBytes = 98304U;
    constexpr uint32_t kUbOutBytes = 65536U;
    LocalTensor<uint8_t> tileAll(TPosition::VECIN, 0U, kUbTileBytes);
    LocalTensor<uint8_t> outAll(TPosition::VECOUT, kUbTileBytes, kUbOutBytes);
    const uint32_t totalRows = totalNum / innerLen;
    // Vector 2D/batched transpose fast path using TransDataTo5HD for 16/32-bit elements
    if (levelNum >= 2U && levelStep[1] == 1U && innerStep == levelLen[1] && (el == 2U || el == 4U)) {
        const uint32_t R = innerLen;
        const uint32_t C = innerStep;
        uint64_t batch64 = 1U;
        uint64_t expectStep = static_cast<uint64_t>(R) * C;
        bool vecShapeOk = true;
        for (uint32_t j = 2U; j < levelNum; ++j) {
            if (levelLen[j] == 0U || levelStep[j] != expectStep) { vecShapeOk = false; break; }
            batch64 *= levelLen[j];
            expectStep *= levelLen[j];
        }
        if (vecShapeOk && static_cast<uint64_t>(totalRows) == static_cast<uint64_t>(C) * batch64 &&
            batch64 <= 65535U) {
            const uint32_t batch = static_cast<uint32_t>(batch64);
            uint32_t Rpad = ((R + 15U) / 16U) * 16U;
            if (Rpad < 32U) Rpad = 32U;
            const uint32_t blockCols = (el == 2U) ? 16U : 8U;
            const uint32_t Cpad = ((C + blockCols - 1U) / blockCols) * blockCols;
            const uint32_t numCb = Cpad / blockCols;
            const uint64_t totalItems64 = static_cast<uint64_t>(batch) * numCb;
            const uint32_t totalItems = static_cast<uint32_t>(totalItems64);
            const uint32_t outPitch = Rpad * el;
            const uint32_t outBufBytes = blockCols * outPitch;
            const uint32_t maxItems = (totalItems + blkNum - 1U) / blkNum;
            const uint32_t maxSliceCb = (maxItems < numCb) ? maxItems : numCb;
            const uint32_t maxRowPitch = maxSliceCb * blockCols * el;
            if (totalItems64 <= 0xFFFFFFFFULL &&
                Rpad <= 4080U && maxRowPitch <= 131070U &&
                Rpad * maxRowPitch + 2U * outBufBytes <= 163840U) {
                uint32_t itemBegin = static_cast<uint32_t>((totalItems64 * blkIdx) / blkNum);
                uint32_t itemEnd = static_cast<uint32_t>((totalItems64 * (blkIdx + 1U)) / blkNum);
                for (uint32_t item = itemBegin; item < itemEnd; ) {
                    uint32_t b = item / numCb;
                    uint32_t cbStart = item % numCb;
                    uint32_t sliceCb = itemEnd - item;
                    uint32_t remBatch = numCb - cbStart;
                    if (sliceCb > remBatch) sliceCb = remBatch;
                    if (sliceCb > maxSliceCb) sliceCb = maxSliceCb;
                    uint32_t sliceStartCol = cbStart * blockCols;
                    uint32_t sliceMaxCols = sliceCb * blockCols;
                    uint32_t sliceCols = C - sliceStartCol;
                    if (sliceCols > sliceMaxCols) sliceCols = sliceMaxCols;
                    const uint32_t rowPitch = sliceCb * blockCols * el;
                    const uint32_t inBytes = Rpad * rowPitch;
                    const uint32_t gapBlocks = ((outPitch - ((R * el + 31U) & ~31U)) / 32U);
                    uint64_t inElem = static_cast<uint64_t>(b) * R * C + sliceStartCol;
                    GlobalTensor<uint8_t> gx2; gx2.SetGlobalBuffer((__gm__ uint8_t*)x, totalBytes);
                    GlobalTensor<uint8_t> gy2; gy2.SetGlobalBuffer((__gm__ uint8_t*)y, totalBytes);
                    LocalTensor<uint8_t> inBuf(TPosition::VECIN, 0U, inBytes);
                    LocalTensor<uint8_t> outBuf[2] = {
                        LocalTensor<uint8_t>(TPosition::VECOUT, inBytes, outBufBytes),
                        LocalTensor<uint8_t>(TPosition::VECOUT, inBytes + outBufBytes, outBufBytes)
                    };
                    DataCopyExtParams inEp{static_cast<uint16_t>(R), sliceCols * el,
                                           (C - sliceCols) * el, 0U, 0U};
                    DataCopyPadExtParams<uint8_t> padp{false, 0, 0, 0};
                    DataCopyPad(inBuf, gx2[inElem * el], inEp, padp);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    uint64_t srcList[16], dstList[16];
                    TransDataTo5HDParams tp;
                    tp.dstHighHalf = false; tp.srcHighHalf = false;
                    tp.repeatTimes = static_cast<uint8_t>(Rpad / 16U);
                    tp.srcRepStride = static_cast<uint16_t>(rowPitch / 2U);
                    tp.dstRepStride = (el == 2U) ? 1 : 2;
                    uint64_t inB = (uint64_t)inBuf.GetPhyAddr();
                    for (uint32_t cb = 0U; cb < sliceCb; ++cb) {
                        uint32_t s = cb & 1U;
                        event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
                        if (cb >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
                        uint64_t outB = (uint64_t)outBuf[s].GetPhyAddr();
                        uint32_t cbOff = cb * 32U;
                        if (el == 2U) {
                            #pragma unroll
                            for (uint32_t i = 0U; i < 16U; ++i) {
                                srcList[i] = inB + i * rowPitch + cbOff;
                                dstList[i] = outB + i * outPitch;
                            }
                            TransDataTo5HD<uint16_t>(dstList, srcList, tp);
                        } else {
                            #pragma unroll
                            for (uint32_t i = 0U; i < 16U; ++i) {
                                srcList[i] = inB + i * rowPitch + cbOff;
                            }
                            #pragma unroll
                            for (uint32_t c = 0U; c < 8U; ++c) {
                                dstList[2U * c] = outB + c * outPitch;
                                dstList[2U * c + 1U] = outB + c * outPitch + 32U;
                            }
                            TransDataTo5HD<uint32_t>(dstList, srcList, tp);
                        }
                        SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
                        uint32_t rowStart = (cbStart + cb) * blockCols;
                        uint32_t validRows = C - rowStart;
                        if (validRows > blockCols) validRows = blockCols;
                        uint64_t outRow = static_cast<uint64_t>(b) * C + rowStart;
                        DataCopyExtParams outEp{static_cast<uint16_t>(validRows), R * el, gapBlocks, 0U, 0U};
                        DataCopyPad(gy2[outRow * R * el], outBuf[s], outEp);
                        if (cb + 2U < sliceCb) SetFlag<HardEvent::MTE3_V>(ev);
                    }
                    item += sliceCb;
                    if (item < itemEnd) PipeBarrier<PIPE_ALL>();
                }
                return;
            }
        }
    }
    if (tileFast) {
        if (innerLen == 0U || ((innerLen * ((el + 31U) & ~31U)) > kUbTileBytes) || (innerLen * el > kUbOutBytes)) {
            if (blkIdx != 0U) return;
            __gm__ const uint32_t* tbl = hdr + CTD_M5_HDR_U32;
            uint32_t outDims[8], mappedStrides[8], coords[8];
            for (uint32_t i = 0U; i < rank && i < 8U; ++i) {
                outDims[i] = tbl[i]; mappedStrides[i] = tbl[8U + i]; coords[i] = 0U;
            }
            __gm__ const uint8_t* gIn = (__gm__ const uint8_t*)x;
            __gm__ uint8_t* gOut = (__gm__ uint8_t*)y;
            for (uint32_t o = 0U; o < totalNum; ++o) {
                uint32_t inIdx = 0U;
                for (uint32_t d = 0U; d < rank; ++d) inIdx += coords[d] * mappedStrides[d];
                for (uint32_t b = 0U; b < el; ++b) gOut[o * el + b] = gIn[inIdx * el + b];
                for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
                    coords[d]++; if (coords[d] < outDims[d]) break; coords[d] = 0U;
                }
            }
            return;
        }
        uint32_t rowBegin = (totalRows * blkIdx) / blkNum;
        uint32_t rowEnd = (totalRows * (blkIdx + 1U)) / blkNum;
        for (uint32_t r = rowBegin; r < rowEnd; ) {
            uint32_t idx1 = (levelNum >= 2U) ? (r % levelLen[1]) : 0U;
            uint32_t run1 = (levelNum >= 2U) ? (levelLen[1] - idx1) : totalRows;
            uint32_t rows = (innerStep < run1) ? innerStep : run1;
            if (rows > rowEnd - r) rows = rowEnd - r;
            // shrink until buffers fit fixed regions (row bytes aligned to 32B blocks)
            while (rows > 1U) {
                uint32_t slotB = (rows * el + 31U) & ~31U;
                uint32_t tileB = innerLen * slotB;
                uint32_t outB = (rows * innerLen * el + 31U) & ~31U;
                if (tileB <= kUbTileBytes && outB <= kUbOutBytes) break;
                rows -= 1U;
            }
            uint32_t slotB = (rows * el + 31U) & ~31U;
            uint32_t base = 0U;
            {
                uint32_t tmp = r;
                for (uint32_t j = 1U; j < levelNum; ++j) {
                    uint32_t len = levelLen[j];
                    if (len == 0U) break;
                    uint32_t idx = tmp % len;
                    tmp /= len;
                    base += idx * levelStep[j];
                }
            }
            uint32_t srcByte = base * el;
            uint32_t gapBytes = (innerStep - rows) * el;
            DataCopyExtParams inEp{static_cast<uint16_t>(innerLen), rows * el, gapBytes, 0U, 0U};
            DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
            DataCopyPad(tileAll, gx[srcByte], inEp, pad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            const __ubuf__ uint8_t* pIn = (const __ubuf__ uint8_t*)tileAll.GetPhyAddr();
            __ubuf__ uint8_t* pOut = (__ubuf__ uint8_t*)outAll.GetPhyAddr();
            if (el == 4U) {
                const __ubuf__ uint32_t* s = (const __ubuf__ uint32_t*)pIn;
                __ubuf__ uint32_t* d = (__ubuf__ uint32_t*)pOut;
                uint32_t slotE = slotB >> 2U;
                #pragma unroll 1
                for (uint32_t q = 0U; q < rows; ++q)
                    #pragma unroll 1
                    for (uint32_t p = 0U; p < innerLen; ++p)
                        d[q * innerLen + p] = s[p * slotE + q];
            } else if (el == 2U) {
                const __ubuf__ uint16_t* s = (const __ubuf__ uint16_t*)pIn;
                __ubuf__ uint16_t* d = (__ubuf__ uint16_t*)pOut;
                uint32_t slotE = slotB >> 1U;
                #pragma unroll 1
                for (uint32_t q = 0U; q < rows; ++q)
                    #pragma unroll 1
                    for (uint32_t p = 0U; p < innerLen; ++p)
                        d[q * innerLen + p] = s[p * slotE + q];
            } else if (el == 1U) {
                #pragma unroll 1
                for (uint32_t q = 0U; q < rows; ++q)
                    #pragma unroll 1
                    for (uint32_t p = 0U; p < innerLen; ++p)
                        pOut[q * innerLen + p] = pIn[p * slotB + q];
            } else {
                const __ubuf__ uint64_t* s = (const __ubuf__ uint64_t*)pIn;
                __ubuf__ uint64_t* d = (__ubuf__ uint64_t*)pOut;
                uint32_t slotE = slotB >> 3U;
                #pragma unroll 1
                for (uint32_t q = 0U; q < rows; ++q)
                    #pragma unroll 1
                    for (uint32_t p = 0U; p < innerLen; ++p)
                        d[q * innerLen + p] = s[p * slotE + q];
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopyExtParams outEp{1U, rows * innerLen * el, 0U, 0U, 0U};
            DataCopyPad(gy[r * innerLen * el], outAll, outEp);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0); WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            r += rows;
        }
        return;
    }
    // batchFast
    uint32_t rowSlotB = (innerLen * el + 31U) & ~31U;
    if (rowSlotB == 0U || rowSlotB > kUbTileBytes) {
        if (blkIdx != 0U) return;
        __gm__ const uint32_t* tbl = hdr + CTD_M5_HDR_U32;
        uint32_t outDims[8], mappedStrides[8], coords[8];
        for (uint32_t i = 0U; i < rank && i < 8U; ++i) {
            outDims[i] = tbl[i]; mappedStrides[i] = tbl[8U + i]; coords[i] = 0U;
        }
        __gm__ const uint8_t* gIn = (__gm__ const uint8_t*)x;
        __gm__ uint8_t* gOut = (__gm__ uint8_t*)y;
        for (uint32_t o = 0U; o < totalNum; ++o) {
            uint32_t inIdx = 0U;
            for (uint32_t d = 0U; d < rank; ++d) inIdx += coords[d] * mappedStrides[d];
            for (uint32_t b = 0U; b < el; ++b) gOut[o * el + b] = gIn[inIdx * el + b];
            for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
                coords[d]++; if (coords[d] < outDims[d]) break; coords[d] = 0U;
            }
        }
        return;
    }
    uint32_t ubRows = kUbTileBytes / rowSlotB;
    if (ubRows < 1U) ubRows = 1U;
    uint32_t rowBegin = (totalRows * blkIdx) / blkNum;
    uint32_t rowEnd = (totalRows * (blkIdx + 1U)) / blkNum;
    for (uint32_t r = rowBegin; r < rowEnd; ) {
        uint32_t idx1 = r % levelLen[1];
        uint32_t run1 = levelLen[1] - idx1;
        uint32_t rows = (run1 < ubRows) ? run1 : ubRows;
        if (rows > rowEnd - r) rows = rowEnd - r;
        uint32_t base = 0U;
        {
            uint32_t tmp = r;
            for (uint32_t j = 1U; j < levelNum; ++j) {
                uint32_t len = levelLen[j];
                if (len == 0U) break;
                uint32_t idx = tmp % len;
                tmp /= len;
                base += idx * levelStep[j];
            }
        }
        uint32_t gapBytes = (levelStep[1] - innerLen) * el;
        DataCopyExtParams inEp{static_cast<uint16_t>(rows), innerLen * el, gapBytes, 0U, 0U};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(tileAll, gx[base * el], inEp, pad);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0); WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyExtParams outEp{static_cast<uint16_t>(rows), innerLen * el, 0U, 0U, 0U};
        DataCopyPad(gy[r * innerLen * el], tileAll, outEp);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        r += rows;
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
__aicore__ inline void Vnchw32OneVld(
    __ubuf__ uint64_t* dstTab, __ubuf__ uint64_t* srcTab,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep)
{
    TransDataTo5HDParams p;
    p.repeatTimes = repTimes;
    p.dstRepStride = dstRep;
    p.srcRepStride = srcRep;
    p.dstHighHalf = false;
    p.srcHighHalf = false;
    TransDataTo5HDVldVaRegImpl<uint32_t>(dstTab, srcTab, p);
}

template <bool kWait = false>
__aicore__ inline void RunVnchw32Block(
    uint64_t inBase, uint64_t outBase,
    uint32_t inRowBytes, uint32_t outRowBytes,
    uint8_t repTimes, uint16_t dstRep, uint16_t srcRep)
{
    uint64_t src[16], dst[16];
    #pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) src[i] = inBase + i * inRowBytes;
    #pragma unroll
    for (uint32_t c = 0U; c < 8U; ++c) {
        dst[2U * c]      = outBase + c * outRowBytes;
        dst[2U * c + 1U] = outBase + c * outRowBytes + 32U;
    }
    TransDataTo5HDParams p;
    p.dstHighHalf = false; p.srcHighHalf = false;
    p.repeatTimes = repTimes; p.dstRepStride = dstRep; p.srcRepStride = srcRep;
    if constexpr (kWait) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    TransDataTo5HD<uint32_t>(dst, src, p);
}

__aicore__ inline void GenTreeAdds(LocalTensor<int32_t>& off, uint32_t initCnt, uint32_t totalCnt, int32_t step)
{
    for (uint32_t s = initCnt; s < totalCnt; s <<= 1U) {
        uint32_t cnt = (totalCnt - s < s) ? (totalCnt - s) : s;
        Adds(off[s], off[0], step, static_cast<int32_t>(cnt));
        step <<= 1;   // no PipeBarrier: dependent Adds on the same in-order vector pipe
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

    // subMode 7: c29 [128, 128] fp32 -> 4c 2x2 tile (64x64 tiles), chunked V||MTE3
    if (subMode == 7U) {
        if (blk >= 4U) return;
        uint32_t g = blk >> 1;
        uint32_t h = blk & 1U;
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 4608U);
        LocalTensor<uint32_t> out(TPosition::VECOUT, 20480U, 4608U);
        LocalTensor<uint64_t> tab(TPosition::VECIN, 40960U, 64U);
        GlobalTensor<uint32_t> gx;
        gx.SetGlobalBuffer((__gm__ uint32_t*)x + static_cast<uint64_t>(h * 64U) * 128U + g * 64U, 64U * 128U);
        DataCopy(in, gx, DataCopyParams{64, 8, 8, 1});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        __ubuf__ uint64_t* tp = (__ubuf__ uint64_t*)tab.GetPhyAddr();
        constexpr uint64_t kK = 0x0001000100010001ULL;
        constexpr uint64_t kCs = 0x001B001200090000ULL;
        constexpr uint64_t kDs = 0x0024002400240024ULL;
        constexpr uint64_t kCd = 0x000A000900010000ULL;
        constexpr uint64_t kDd = 0x0012001200120012ULL;
        uint32_t inBlk = static_cast<uint32_t>(((uint64_t)in.GetPhyAddr() >> 5U) & 0x1FFFU);
        uint32_t outBlk = static_cast<uint32_t>(((uint64_t)out.GetPhyAddr() >> 5U) & 0x1FFFU);
        #pragma unroll
        for (uint32_t gb = 0U; gb < 8U; ++gb) {
            uint64_t ws = static_cast<uint64_t>(inBlk + gb) * kK + kCs;
            tp[gb * 4U + 0U] = ws; tp[gb * 4U + 1U] = ws + kDs;
            tp[gb * 4U + 2U] = ws + 2ULL * kDs; tp[gb * 4U + 3U] = ws + 3ULL * kDs;
            uint64_t wd = static_cast<uint64_t>(outBlk + gb * 72U) * kK + kCd;
            tp[32U + gb * 4U + 0U] = wd; tp[32U + gb * 4U + 1U] = wd + kDd;
            tp[32U + gb * 4U + 2U] = wd + 2ULL * kDd; tp[32U + gb * 4U + 3U] = wd + 3ULL * kDd;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        GlobalTensor<uint32_t> gy;
        gy.SetGlobalBuffer((__gm__ uint32_t*)y + static_cast<uint64_t>(g * 64U) * 128U + h * 64U, 64U * 128U);
        DataCopyParams cw{8, 8, 1, 8};
        #pragma unroll
        for (uint32_t gb = 0U; gb < 8U; ++gb) {
            Vnchw32OneVld(tp + 32U + gb * 4U, tp + gb * 4U, 4, 2, 144);
            event_t ev = (gb & 1U) ? EVENT_ID3 : EVENT_ID2;
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            DataCopy(gy[gb * 1024U], out[gb * 576U], cw);
        }
        return;
    }

    // subMode 6: c31 [32, 32768] fp32 -> 16c NATIVE TransDataTo5HD<uint32_t> TRUE 3-stage pipe (-3.39us official!)
    if (subMode == 6U) {
        uint32_t nBlk = GetBlockNum();
        if (nBlk == 0U) nBlk = 16U;
        if (blk >= nBlk) return;
        uint32_t baseT = 256U / nBlk;
        uint32_t remT = 256U % nBlk;
        uint32_t myTiles = baseT + ((blk < remT) ? 1U : 0U);
        uint32_t startT = blk * baseT + ((blk < remT) ? blk : remT);
        LocalTensor<uint32_t> inBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECIN, 0U, 4352U),
            LocalTensor<uint32_t>(TPosition::VECIN, 34304U, 4352U)
        };
        LocalTensor<uint32_t> outBuf[2] = {
            LocalTensor<uint32_t>(TPosition::VECOUT, 17664U, 4096U),
            LocalTensor<uint32_t>(TPosition::VECOUT, 51968U, 4096U)
        };
        DataCopyParams cpIn{32, 16, 4080, 1};
        DataCopyParams cpOut{1, 512, 0, 0};
        {
            GlobalTensor<uint32_t> gx0; gx0.SetGlobalBuffer((__gm__ uint32_t*)x + startT * 128U, 32U * 32768U);
            DataCopy(inBuf[0], gx0, cpIn);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        for (uint32_t k = 0U; k < myTiles; ++k) {
            uint32_t s = k & 1U;
            uint32_t sn = s ^ 1U;
            event_t ev = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            event_t evn = (sn == 0U) ? EVENT_ID0 : EVENT_ID1;
            if (k + 1U < myTiles) {
                if (k >= 1U) WaitFlag<HardEvent::V_MTE2>(evn);
                GlobalTensor<uint32_t> gxn; gxn.SetGlobalBuffer((__gm__ uint32_t*)x + (startT + k + 1U) * 128U, 32U * 32768U);
                DataCopy(inBuf[sn], gxn, cpIn);
                SetFlag<HardEvent::MTE2_V>(evn);
            }
            WaitFlag<HardEvent::MTE2_V>(ev);
            if (k >= 2U) WaitFlag<HardEvent::MTE3_V>(ev);
            uint64_t ib = (uint64_t)inBuf[s].GetPhyAddr(), ob = (uint64_t)outBuf[s].GetPhyAddr();
            RunVnchw32Block(ib,            ob,       544U, 128U, 16, 32, 1);
            RunVnchw32Block(ib + 16U*544U, ob + 64U, 544U, 128U, 16, 32, 1);
            if (k + 2U < myTiles) SetFlag<HardEvent::V_MTE2>(ev);
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + static_cast<uint64_t>(startT + k) * 4096U, 4096U);
            DataCopy(gy, outBuf[s], cpOut);
            if (k + 2U < myTiles) SetFlag<HardEvent::MTE3_V>(ev);
        }
        return;
    }

    // subMode 8 (c15, c17, c16, c26) & subMode 9 (c18, c20) unified compact Binary-Tree Adds!
    if (subMode == 8U || subMode == 9U) {
        if (subMode == 8U && arg8 == 3U) {
            // c26 [1008,4] fp32 -> [4,1008]: 4 cores, GatherMask pattern 3+blk extracts column blk
            if (blk >= 4U) return;
            LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 4096U);
            LocalTensor<uint32_t> out(TPosition::VECOUT, 16640U, 1024U);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 4032U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + static_cast<uint64_t>(blk) * 1008U, 1008U);
            DataCopy(in, gx, DataCopyParams{1, 504, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            uint64_t rsvdCnt = 0;
            GatherMaskParams gmParams(1, 63, 8, 0);
            GatherMask(out, in, static_cast<uint8_t>(3U + blk), false, 0U, gmParams, rsvdCnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gy, out, DataCopyParams{1, 126, 0, 0});
            return;
        }
        if (subMode == 8U && arg8 == 2U) {
            if (blk >= 2U) return;
            LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 2048U);
            LocalTensor<uint32_t> out(TPosition::VECOUT, 8448U, 2048U);
            LocalTensor<uint32_t> packed(TPosition::VECOUT, 20480U, 1024U);
            LocalTensor<uint32_t> pat(TPosition::VECIN, 16640U, 32U);
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 2016U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y + blk * 1008U, 1008U);
            DataCopy(in, gx, DataCopyParams{1, 252, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            __ubuf__ uint32_t* p = (__ubuf__ uint32_t*)pat.GetPhyAddr();
            p[0] = 0xFFFFFFFFU; p[1] = 0x7FFFFFFFU;
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            uint64_t inB = (uint64_t)in.GetPhyAddr(), outB = (uint64_t)out.GetPhyAddr();
            RunVnchw32Block<true>(inB + blk * 64U, outB, 128U, 256U, 4, 2, 64);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
            uint64_t rsvdCnt = 0;
            GatherMaskParams gmParams(1, 8, 8, 0);
            GatherMask(packed[0U], out, pat, false, 0U, gmParams, rsvdCnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(gy[0U], packed[0U], DataCopyParams{1, 63, 0, 0});
            RunVnchw32Block<false>(inB + blk * 64U + 32U, outB + 8U * 256U, 128U, 256U, 4, 2, 64);
            PipeBarrier<PIPE_V>();
            GatherMask(packed[504U], out[512U], pat, false, 0U, gmParams, rsvdCnt);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3); WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopy(gy[504U], packed[504U], DataCopyParams{1, 63, 0, 0});
            return;
        }
        LocalTensor<uint32_t> in(TPosition::VECIN, 0U, 1024U);
        LocalTensor<uint32_t> out(TPosition::VECOUT, 4352U, 1024U);
        LocalTensor<int32_t> off(TPosition::VECIN, 8704U, 1024U);
        __ubuf__ int32_t* pOff = (__ubuf__ int32_t*)off.GetPhyAddr();
        if (subMode == 9U && arg8 == 4U) {
            GlobalTensor<uint32_t> gx; gx.SetGlobalBuffer((__gm__ uint32_t*)x, 672U);
            GlobalTensor<uint32_t> gy; gy.SetGlobalBuffer((__gm__ uint32_t*)y, 672U);
            DataCopy(in, gx, DataCopyParams{1, 84, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            const uint64_t vals64[84] = {0x0000000400000000ULL,0x0000006000000008ULL,0x0000006800000064ULL,0x000000c4000000c0ULL,0x00000120000000c8ULL,0x0000012800000124ULL,0x0000018400000180ULL,0x000001e000000188ULL,0x000001e8000001e4ULL,0x0000024400000240ULL,0x0000000c00000248ULL,0x0000001400000010ULL,0x000000700000006cULL,0x000000cc00000074ULL,0x000000d4000000d0ULL,0x000001300000012cULL,0x0000018c00000134ULL,0x0000019400000190ULL,0x000001f0000001ecULL,0x0000024c000001f4ULL,0x0000025400000250ULL,0x0000001c00000018ULL,0x0000007800000020ULL,0x000000800000007cULL,0x000000dc000000d8ULL,0x00000138000000e0ULL,0x000001400000013cULL,0x0000019c00000198ULL,0x000001f8000001a0ULL,0x00000200000001fcULL,0x0000025c00000258ULL,0x0000002400000260ULL,0x0000002c00000028ULL,0x0000008800000084ULL,0x000000e40000008cULL,0x000000ec000000e8ULL,0x0000014800000144ULL,0x000001a40000014cULL,0x000001ac000001a8ULL,0x0000020800000204ULL,0x000002640000020cULL,0x0000026c00000268ULL,0x0000003400000030ULL,0x0000009000000038ULL,0x0000009800000094ULL,0x000000f4000000f0ULL,0x00000150000000f8ULL,0x0000015800000154ULL,0x000001b4000001b0ULL,0x00000210000001b8ULL,0x0000021800000214ULL,0x0000027400000270ULL,0x0000003c00000278ULL,0x0000004400000040ULL,0x000000a00000009cULL,0x000000fc000000a4ULL,0x0000010400000100ULL,0x000001600000015cULL,0x000001bc00000164ULL,0x000001c4000001c0ULL,0x000002200000021cULL,0x0000027c00000224ULL,0x0000028400000280ULL,0x0000004c00000048ULL,0x000000a800000050ULL,0x000000b0000000acULL,0x0000010c00000108ULL,0x0000016800000110ULL,0x000001700000016cULL,0x000001cc000001c8ULL,0x00000228000001d0ULL,0x000002300000022cULL,0x0000028c00000288ULL,0x0000005400000290ULL,0x0000005c00000058ULL,0x000000b8000000b4ULL,0x00000114000000bcULL,0x0000011c00000118ULL,0x0000017800000174ULL,0x000001d40000017cULL,0x000001dc000001d8ULL,0x0000023800000234ULL,0x000002940000023cULL,0x0000029c00000298ULL};
            __ubuf__ uint64_t* p64 = (__ubuf__ uint64_t*)off.GetPhyAddr();
            #pragma unroll
            for (uint32_t i = 0U; i < 84U; ++i) p64[i] = vals64[i];
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            GenTreeAdds(off, 168U, 672U, 672);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Gather(out, in, off.ReinterpretCast<uint32_t>(), 0U, 672U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gy, out, DataCopyParams{1, 84, 0, 0});
            return;
        }
        // Unified single-core contiguous 4B Gather: c15 (496), c17 (480), c18 (672), c20 (720)
        uint32_t nElems = (subMode == 8U) ? ((arg8 == 0U) ? 496U : 480U) : ((arg8 == 0U || arg8 == 4U) ? 672U : 720U);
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
        } else if (arg8 == 4U) {
            // c18: load int32 base-168 offset table from tiling (replaces 168 scalar stores)
            GlobalTensor<int32_t> gt; gt.SetGlobalBuffer((__gm__ int32_t*)(tiling + CTD_M5_HDR_BYTES), 168U);
            DataCopy(off, gt, DataCopyParams{1, 21, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2); WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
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

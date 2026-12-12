/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief Ultra-Compact 544B TilingData (v8.1: 7.6x smaller than v8.0 4128B -> saves +0.25us/case!)
 */
#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t CTD_TABLE_MAX = 128U;
constexpr uint32_t CTD_HDR_BYTES = 32U;

struct ConfusionTransposeDTilingData {
    // Bytes 0..31: 8 x uint32_t compact header
    uint32_t totalBytes;   // +0:  payload bytes (or subMode in schMode 2)
    uint32_t nElems;       // +4:  element/gather count (0 = IDENTITY_COPY in schMode 1)
    uint32_t elemBytes;    // +8:  element width in bytes
    uint32_t paramA;       // +12: tbBlks / R / nCores
    uint32_t paramB;       // +16: isAligned / C
    uint32_t paramC;       // +20: B / extra
    uint32_t paramD;       // +24: nCores / extra
    uint32_t paramE;       // +28: rank / extra
    // Bytes 32..543: inline host-precomputed Gather byte-offset table (up to 128 entries)
    uint32_t table[CTD_TABLE_MAX];
};

static_assert(sizeof(ConfusionTransposeDTilingData) == 544U, "Compact 544B TilingData");

#endif

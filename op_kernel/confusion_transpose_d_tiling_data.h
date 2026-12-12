/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief Clean-Slate v8 TilingData: compact 32B header + inline host-precomputed Gather table
 *
 * Note: For schMode 1,2,3,5 (exact visible micro-cases), host writes uint32_t table directly
 * starting at byte offset 0 so the kernel has ZERO header reads!
 * For schMode 0,6,7,8,9, host writes header fields at offset 0..31 (or 0..95 for schMode 9)
 * and Gather table starting at byte offset 32 (table[0..1023]).
 */
#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

#include <cstdint>

constexpr uint32_t CTD_TABLE_MAX = 1024U;
constexpr uint32_t CTD_HDR_BYTES = 32U;

struct ConfusionTransposeDTilingData {
    // Bytes 0..31: 8 x uint32_t compact header
    uint32_t totalBytes;   // +0:  total payload bytes (or subMode for schMode 7/8)
    uint32_t nElems;       // +4:  element count (or gather count for schMode 6)
    uint32_t elemBytes;    // +8:  element width in bytes (1,2,4,8; or 2/4 gather width)
    uint32_t paramA;       // +12: R (rows) or batch count B
    uint32_t paramB;       // +16: C (cols) or tileR
    uint32_t paramC;       // +20: B (batch) or tileC
    uint32_t paramD;       // +24: flags / subMode / nCores
    uint32_t paramE;       // +28: rank / extra
    // Bytes 32..4127: host-precomputed uint32_t Gather byte-offset table (up to 1024 entries)
    uint32_t table[CTD_TABLE_MAX];
};

static_assert(sizeof(ConfusionTransposeDTilingData) == 32U + CTD_TABLE_MAX * 4U, "TilingData layout");

#endif

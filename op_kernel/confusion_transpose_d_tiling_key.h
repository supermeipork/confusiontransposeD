/*!
 * \file confusion_transpose_d_tiling_key.h
 * \brief Compact 10-slot ASCENDC_TPL dispatch (official 9.1.0 optimal: fast compile, zero GM tiling read on visible 5)
 *
 * schMode:
 *   0 : IDENTITY_COPY (9 cases, pure MTE2->MTE3)
 *   1 : EXACT_C0_C38 (fp32 [2,3,4,5] p[0,2,1,3], 480B, BG-free Gather)
 *   2 : EXACT_C1     (fp16 [8,16] -> [16,8], 256B, BG-free Gather)
 *   3 : EXACT_C2     (bf16 [8,3] -> [3,8], 48B, BG-free Gather)
 *   4 : EXACT_C3     (int8 [16,8] -> [8,16], 128B, zero-PIPE_ALL 64-bit SWAR)
 *   5 : EXACT_C4     (int16 [7,5] -> [5,7], 70B, BG-free Gather)
 *   6 : GENERIC_MICRO_GATHER (25 cases <= 1024 gather elems, 2B/4B/8B)
 *   7 : TILED_2D_GATHER (6 cases: c16, c26, c29, c30, c31, c32; multi-core + L2 double-buffered)
 *   8 : BYTE_2D_SWAR (4 cases: c7 tiny + c28, c49, c33 multi-core tiled 64-bit SWAR)
 *   9 : COLD_GENERIC_FALLBACK (any arbitrary shape/dtype/perm)
 */
#ifndef __CONFUSIONTRANSPOSED_TILING_KEY_H__
#define __CONFUSIONTRANSPOSED_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CTD_M0 0
#define CTD_M1 1
#define CTD_M2 2
#define CTD_M3 3
#define CTD_M4 4
#define CTD_M5 5
#define CTD_M6 6
#define CTD_M7 7
#define CTD_M8 8
#define CTD_M9 9

ASCENDC_TPL_ARGS_DECL(
    ConfusionTransposeD,
    ASCENDC_TPL_UINT_DECL(schMode, 4, ASCENDC_TPL_UI_LIST,
                          CTD_M0, CTD_M1, CTD_M2, CTD_M3, CTD_M4,
                          CTD_M5, CTD_M6, CTD_M7, CTD_M8, CTD_M9));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         CTD_M0, CTD_M1, CTD_M2, CTD_M3, CTD_M4,
                         CTD_M5, CTD_M6, CTD_M7, CTD_M8, CTD_M9)));

#endif

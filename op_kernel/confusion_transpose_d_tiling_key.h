/*!
 * \file confusion_transpose_d_tiling_key.h
 * \brief Exact 6-Slot ASCENDC_TPL (v8.2: Probe 7's 6-TPL + 512B law, 3-bit key)
 *
 * schMode:
 *   0 : EXACT_480B_120x4B_ALIGNED (c0 VIS + c6, c19, c38, c41, c43 — 6 cases, ZERO GM read!)
 *   1 : EXACT_256B_128x2B_ALIGNED (c1 VIS — ZERO GM read!)
 *   2 : EXACT_48B_24x2B_UNALIGNED (c2 VIS — ZERO GM read!)
 *   3 : EXACT_C3_128B_SWAR        (c3 VIS — ZERO GM read, 0 B user stack!)
 *   4 : EXACT_70B_35x2B_UNALIGNED (c4 VIS — ZERO GM read!)
 *   5 : HIDDEN_FAST_DISPATCH      (all remaining 40 hidden cases + cold fallback; noinline heavy helpers!)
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

ASCENDC_TPL_ARGS_DECL(
    ConfusionTransposeD,
    ASCENDC_TPL_UINT_DECL(schMode, 3, ASCENDC_TPL_UI_LIST,
                          CTD_M0, CTD_M1, CTD_M2, CTD_M3, CTD_M4, CTD_M5));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         CTD_M0, CTD_M1, CTD_M2, CTD_M3, CTD_M4, CTD_M5)));

#endif

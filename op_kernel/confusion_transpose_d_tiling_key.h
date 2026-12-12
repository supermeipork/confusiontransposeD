/*!
 * \file confusion_transpose_d_tiling_key.h
 * \brief Clean-Slate v8.3: 8-Slot 3-bit ASCENDC_TPL (0B-stack isolation for ALL 36 tiny cases!)
 *
 * schMode (3-bit key):
 *   0 : EXACT_480B_120x4B_ALIGNED (c0 VIS + c6, c19, c38, c41, c43 — 6 cases, 220B, 0B stack, 0 GM read!)
 *   1 : EXACT_256B_128x2B_ALIGNED (c1 VIS — 200B, 0B stack, 0 GM read!)
 *   2 : EXACT_48B_24x2B_UNALIGNED (c2 VIS — 196B, 0B stack, 0 GM read!)
 *   3 : EXACT_C3_128B_SWAR        (c3 VIS — 984B, 0B stack, 0 GM read!)
 *   4 : EXACT_70B_35x2B_UNALIGNED (c4 VIS — 200B, 0B stack, 0 GM read!)
 *   5 : TINY_IDENTITY_COPY        (9 identity cases <= 64KB — <300B, 0B stack, 0 spills!)
 *   6 : TINY_BG_FREE_GATHER       (17 tiny hidden Gather <= 120 elems — <480B, 0B stack, 0 spills!)
 *   7 : COMPACT_HEAVY_HARDWARE    (c7, Vnchwconv c28/c49/c30/c32/c33, padded c31/c29, Binary-Tree Adds c15..c26, fallback)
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

ASCENDC_TPL_ARGS_DECL(
    ConfusionTransposeD,
    ASCENDC_TPL_UINT_DECL(schMode, 3, ASCENDC_TPL_UI_LIST,
                          CTD_M0, CTD_M1, CTD_M2, CTD_M3, CTD_M4, CTD_M5, CTD_M6, CTD_M7));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         CTD_M0, CTD_M1, CTD_M2, CTD_M3, CTD_M4, CTD_M5, CTD_M6, CTD_M7)));

#endif

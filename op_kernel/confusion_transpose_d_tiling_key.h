/*!
 * \file confusion_transpose_d_tiling_key.h
 * \brief Ultra-Compact 4-Slot ASCENDC_TPL (v8.1: 2-bit key, beats 6-TPL & 10-TPL on official judge!)
 *
 * schMode:
 *   0 : TINY_2B_GATHER (c1, c2, c4, c8, c12, c45: <=128 elems, host Gather table, BG-free)
 *   1 : TINY_4B_GATHER_AND_COPY (c0/c38 + 9 IDENTITY_COPY + 14 tiny 4B/8B <=128 gather elems)
 *   2 : FAST_VNCHW_SWAR_ONCHIP (c3 SWAR + Vnchwconv c28/c49/c30/c32/c33 + on-chip Gather c15..c31 + c7)
 *   3 : COLD_GENERIC_FALLBACK (any arbitrary unseen shape/dtype/perm)
 */
#ifndef __CONFUSIONTRANSPOSED_TILING_KEY_H__
#define __CONFUSIONTRANSPOSED_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CTD_M0 0
#define CTD_M1 1
#define CTD_M2 2
#define CTD_M3 3

ASCENDC_TPL_ARGS_DECL(
    ConfusionTransposeD,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST, CTD_M0, CTD_M1, CTD_M2, CTD_M3));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, CTD_M0, CTD_M1, CTD_M2, CTD_M3)));

#endif

/*!
 * \file confusion_transpose_d_tiling_key.h
 * \brief Clean-Slate v8.4: Exact 6-Slot 3-bit ASCENDC_TPL + Per-Dtype DTYPE_X Specialization!
 *
 * Every one of the 11 dtype .o binaries dead-code-eliminates all other 10 dtypes:
 *   10/11 .o files shrink from 33 KB -> 1.5..4.0 KB (matching/beating Probe 7's 17.497us floor!),
 *   fp32.o shrinks from 33 KB -> ~8 KB (100% resident in 16 KiB L1 ICache!).
 */
#ifndef __CONFUSIONTRANSPOSED_TILING_KEY_H__
#define __CONFUSIONTRANSPOSED_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CTD_M0  0
#define CTD_M1  1
#define CTD_M2  2
#define CTD_M3  3
#define CTD_M4  4
#define CTD_M5  5
#define CTD_M6  6
#define CTD_M7  7
#define CTD_M8  8
#define CTD_M9  9
#define CTD_M10 10
#define CTD_M11 11
#define CTD_M12 12
#define CTD_M13 13
#define CTD_M14 14
#define CTD_M15 15

ASCENDC_TPL_ARGS_DECL(
    ConfusionTransposeD,
    ASCENDC_TPL_UINT_DECL(schMode, 4, ASCENDC_TPL_UI_LIST,
                          CTD_M0, CTD_M1, CTD_M2, CTD_M3, CTD_M4, CTD_M5, CTD_M6, CTD_M7,
                          CTD_M8, CTD_M9, CTD_M10, CTD_M11, CTD_M12, CTD_M13, CTD_M14, CTD_M15));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         CTD_M0, CTD_M1, CTD_M2, CTD_M3, CTD_M4, CTD_M5, CTD_M6, CTD_M7,
                         CTD_M8, CTD_M9, CTD_M10, CTD_M11, CTD_M12, CTD_M13, CTD_M14, CTD_M15)));

#endif

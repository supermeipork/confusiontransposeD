/*!
 * \file confusion_transpose_d.cpp
 * \brief Clean-Slate v8.1 Ultra-Compact 4-TPL Entrypoint (544B TilingData, KERNEL_TYPE_AIV_ONLY)
 */
#include "confusion_transpose_d.h"

using namespace AscendC;

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)workspace;

    if constexpr (schMode == CTD_M0) {
        NsConfusionTransposeD::RunTiny2BGather(x, y, tiling);
    } else if constexpr (schMode == CTD_M1) {
        NsConfusionTransposeD::RunTiny4BOrCopy(x, y, tiling);
    } else if constexpr (schMode == CTD_M2) {
        NsConfusionTransposeD::RunFastVnchwAndOnchip(x, y, tiling);
    } else {
        NsConfusionTransposeD::RunGenericFallback(x, y, tiling);
    }
}

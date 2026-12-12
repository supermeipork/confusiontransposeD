/*!
 * \file confusion_transpose_d.cpp
 * \brief Clean-Slate v8.2: Exact 6-TPL + 512B TilingData + KERNEL_TYPE_AIV_ONLY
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
        NsConfusionTransposeD::RunExactGather<480U, 120U, 4U, true>(x, y, tiling);
    } else if constexpr (schMode == CTD_M1) {
        NsConfusionTransposeD::RunExactGather<256U, 128U, 2U, true>(x, y, tiling);
    } else if constexpr (schMode == CTD_M2) {
        NsConfusionTransposeD::RunExactGather<48U, 24U, 2U, false>(x, y, tiling);
    } else if constexpr (schMode == CTD_M3) {
        NsConfusionTransposeD::RunExactC3(x, y);
    } else if constexpr (schMode == CTD_M4) {
        NsConfusionTransposeD::RunExactGather<70U, 35U, 2U, false>(x, y, tiling);
    } else {
        NsConfusionTransposeD::RunHiddenFastDispatch(x, y, tiling);
    }
}

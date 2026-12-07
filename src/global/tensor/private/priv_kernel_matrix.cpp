// priv_kernel_matrix - a helper of the functions of Tensor that several files share
//
// See also: priv_kernel_matrix.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_kernel_matrix.h"

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// The kernel (O, C / groups, kh, kw) as the matrix (O, C kh kw) of the patches' entries
/// (channel-major), zero between the groups.
Tensor priv_kernel_matrix(const Tensor &kernel, int64_t C, int64_t groups) {
    const int64_t O = kernel.size(0), KK = kernel.size(2) * kernel.size(3);
    const int64_t cg = C / groups, og = O / groups;
    const Tensor flat = kernel.reshape({O, cg * KK});
    if (groups == 1) {
        return flat;
    }
    // each group's outputs read its own channels
    std::vector<Tensor> blocks;
    for (int64_t g = 0; g < groups; ++g) {
        std::vector<Tensor> row;
        if (g > 0) {
            row.push_back(flat.zeros_like({og, g * cg * KK}));
        }
        row.push_back(flat.slice(0, g * og, (g + 1) * og));
        if (g + 1 < groups) {
            row.push_back(flat.zeros_like({og, (groups - 1 - g) * cg * KK}));
        }
        blocks.push_back(Tensor::concat(row, 1));
    }
    return Tensor::concat(blocks, 0);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

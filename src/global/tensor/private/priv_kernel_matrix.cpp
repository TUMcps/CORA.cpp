// priv_kernel_matrix - the convolution kernel as a matrix of patch entries
//
// Syntax:
//           Tensor M = priv_kernel_matrix(kernel, C, groups);
//
// Inputs:
//           kernel - the kernel (O, C / groups, kh, kw)
//           C - the number of input channels
//           groups - the number of groups
//
// Outputs:
//           M - the matrix of the patches' entries (O, C), zero between the groups
//
// See also: priv_kernel_matrix.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_kernel_matrix.h"

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of group g: its outputs read its own channels, so zeros stand left and right of its
/// block.
Tensor aux_group_row(const Tensor &flat, int64_t g, int64_t groups, int64_t og, int64_t patch) {
    std::vector<Tensor> row;
    if (g > 0) {
        row.push_back(flat.zeros_like({og, g * patch}));
    }
    row.push_back(flat.slice(0, g * og, (g + 1) * og));
    if (g + 1 < groups) {
        row.push_back(flat.zeros_like({og, (groups - 1 - g) * patch}));
    }
    return Tensor::concat(row, 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The kernel (O, C / groups, kh, kw) as the matrix (O, C kh kw) of the patches' entries
/// (channel-major), zero between the groups.
Tensor priv_kernel_matrix(const Tensor &kernel, int64_t C, int64_t groups) {
    // 1. the outputs, the entries of a patch per channel, and the channels and outputs per group
    const int64_t O = kernel.size(0), KK = kernel.size(2) * kernel.size(3);
    const int64_t cg = C / groups, og = O / groups;
    // 2. the kernel as a matrix (O, C / groups kh kw)
    const Tensor flat = kernel.reshape({O, cg * KK});
    // 3. one group reads all channels
    if (groups == 1) {
        return flat;
    }
    // 4. the rows of the groups, with room for all of them
    std::vector<Tensor> blocks;
    blocks.reserve(static_cast<std::size_t>(groups));
    // 5. each group's rows, with zeros for the channels of the other groups
    for (int64_t g = 0; g < groups; ++g) {
        blocks.push_back(aux_group_row(flat, g, groups, og, cg * KK));
    }
    // 6. the groups stacked
    return Tensor::concat(blocks, 0);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

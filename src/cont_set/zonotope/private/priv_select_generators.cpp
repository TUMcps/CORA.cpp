// priv_select_generators - some columns of a generator matrix, in order
//
// Syntax:
//           Tensor Gs = priv_select_generators(G, columns);
//           Tensor Gs = priv_select_generators(G, columns, axis);
//
// Inputs:
//           G - generators (..., n, m)
//           columns - indices in [0, m), a host list
//           axis - the axis of the columns (negative counts from the end); optional, default: -2
//
// Outputs:
//           Gs - (..., n, k): those columns, also none (k = 0)
//
// See also: Zonotope::compact

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB selects with G(:, idx), which needs no function

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the columns are 0, 1, ..., size - 1 in order.
bool aux_in_order(const std::vector<int64_t> &columns, int64_t size) {
    int64_t next = 0;
    return int64_t(columns.size()) == size &&
           std::all_of(columns.begin(), columns.end(), [&](int64_t j) { return j == next++; });
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_select_generators(const Tensor &G, const std::vector<int64_t> &columns, int axis) {
    // 1. the axis of the columns as a nonnegative number
    const int a = axis < 0 ? int(G.ndim()) + axis : axis;
    // 2. no columns: an empty selection of the shape of G
    if (columns.empty()) {
        Shape shape = G.shape();
        shape[a] = 0;
        return G.zeros_like(shape);
    }
    // 3. all generators in their order: the tensor itself
    if (aux_in_order(columns, G.shape()[a])) {
        return G;
    }
    // 4. else the columns picked
    return G.take(columns, axis);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// select - the matrix that picks dimensions, shared by the projections of the sets
//
// project(dims) of every set is a product with this matrix, so it runs on every backend.

// Authors:       Claude Sonnet 5.5
// Written:       29-September-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora {

/// The (k, n) matrix P with P x = (x[dims[0]], ..., x[dims[k-1]]), on the backend and device of
/// `like`; throws if a dimension is out of 0..n-1.
inline Tensor select_dims(const Tensor &like, const std::vector<int64_t> &dims, int64_t n) {
    const int64_t k = static_cast<int64_t>(dims.size());
    std::vector<double> data(static_cast<std::size_t>(k * n), 0.0);
    for (int64_t i = 0; i < k; ++i) {
        if (dims[i] < 0 || dims[i] >= n) {
            CORA_FAIL(Error::wrong_value, "project: the dimension " + std::to_string(dims[i]) +
                                              " is outside 0.." + std::to_string(n - 1) +
                                              " (dimensions are 0-based)");
        }
        data[static_cast<std::size_t>(i * n + dims[i])] = 1.0;
    }
    return Tensor::like(like, data, {k, n});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// priv_shaped_product - products of a matrix with a set whose elements are tensors
//
// See also: private/priv_shaped_product.h

// Authors:       Claude Opus 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_shaped_product.h"

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_flat.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_shaped_product(const ContSet &S, const Tensor &M, bool right) {
    // 1. the axis that the product runs over
    const Shape shape = S.tensor_shape();
    const int64_t inner = right ? shape.back() : shape[shape.size() - 2];
    // 2. the matrix has as many columns, or rows
    if (!(M.ndim() >= 2 && M.size(right ? -2 : -1) == inner)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the matrix needs " + std::to_string(inner) + (right ? " rows" : " columns") +
                      " for elements of the shape " + shape_text(shape) + ", got the shape " +
                      shape_text(M.shape()) +
                      "; a map of all entries takes the set of vectors (elem_shape (" +
                      std::to_string(S.dim()) + "))");
    }
}

Tensor priv_broadcast_matrix(const ContSet &S, const Tensor &M, bool generators) {
    // 1. the axes of the batch stand before the one of the generators
    const int64_t rank = S.tensor_shape().size();
    return generators && M.ndim() > rank ? M.expand_dims(int(M.ndim() - rank)) : M;
}

std::pair<Tensor, Shape> priv_flat_like(const ContSet &S, const Tensor &y) {
    // 1. the last axes, as many as an element of S has
    Shape shape;
    for (int64_t i = y.ndim() - S.tensor_shape().size(); i < y.ndim(); ++i) {
        shape.push_back(y.shape()[i]);
    }
    // 2. the vectors of their entries
    return {priv_flat(y, shape), shape};
}

std::pair<Tensor, Shape> priv_shaped_product(const ContSet &S, const Tensor &M, const Tensor &x,
                                             bool generators, bool right) {
    // 1. the elements, and the matrix broadcast over them
    const Tensor X = S.shaped(x), N = priv_broadcast_matrix(S, M, generators);
    // 2. the products
    return priv_flat_like(S, right ? X.matmul(N) : N.matmul(X));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

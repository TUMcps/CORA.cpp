// priv_stacking - the helpers of the matrix zonotope that reshape and join matrices
//
// See also: priv_stacking.h

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the reshaping helpers of the matrix zonotope.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/zonotope/private/priv_stacking.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <initializer_list>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Shape priv_replace_tail(const Tensor &t, int k, std::initializer_list<int64_t> tail) {
    // 1. the shape, filled with the axes of t before its last k
    Shape shape;
    // 2. the axes of t before its last k
    for (int64_t d = 0; d + k < t.ndim(); ++d) {
        shape.push_back(t.shape()[d]);
    }
    // 3. then the tail
    for (const int64_t size : tail) {
        shape.push_back(size);
    }
    // 4. the shape
    return shape;
}

Tensor priv_stack_columns(const Tensor &T) {
    // 1. the transpose lists the columns one after the other, in one column of n m entries
    return T.matrix_transpose().reshape(priv_replace_tail(T, 2, {T.size(-2) * T.size(-1), 1}));
}

Tensor priv_unstack_columns(const Tensor &T, int64_t rows) {
    // 1. the columns one after the other are the rows of the transposed matrices
    const int64_t cols = T.size(-1) / rows;
    return T.reshape(priv_replace_tail(T, 1, {cols, rows})).matrix_transpose();
}

Tensor priv_stack_generators(const Tensor &Gs) {
    // 1. the number h of generators
    const int64_t h = Gs.size(-3);
    // 2. each generator as a row of n m entries
    const Tensor rows =
        Gs.matrix_transpose().reshape(priv_replace_tail(Gs, 3, {h, Gs.size(-2) * Gs.size(-1)}));
    // 3. as columns
    return rows.matrix_transpose();
}

// a part without generators is left out: not every backend joins empty tensors
Tensor priv_join(const Tensor &A, const Tensor &B) {
    // 1. B has no generators: A
    if (B.size(-3) == 0) {
        return A;
    }
    // 2. A has none: B
    if (A.size(-3) == 0) {
        return B;
    }
    // 3. else the generators of A, then those of B
    return Tensor::concat({A, B}, -3);
}

Tensor priv_no_generators(const Tensor &C) {
    // 1. zeros without a generator, of the matrix shape
    return C.zeros_like(priv_replace_tail(C, 2, {0, C.size(-2), C.size(-1)}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

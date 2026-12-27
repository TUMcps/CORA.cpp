// priv_stacking - the helpers of the matrix zonotope that reshape and join matrices
//
// Syntax:
//           Tensor v = priv_stack_columns(T);
//           Tensor G = priv_stack_generators(Gs);
//           Tensor J = priv_join(A, B);
//           Tensor Z = priv_no_generators(C);
//
// Inputs:
//           T - matrices (..., n, m)
//           Gs - generators (..., h, n, m)
//           A - generators to join
//           B - generators to join
//           C - the matrix whose shape and backend the result takes
//
// Outputs:
//           v - the matrices stacked into columns (..., n m, 1); entry (i, j) is at j n + i
//           G - the generators as columns (..., n m, h)
//           J - A and B along the generator axis
//           Z - the empty list of generators (..., 0, n, m)
//
// See also: stacked, contains, zonotope.h

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <initializer_list>

namespace cora::sets {

/// The shape of t with its last k axes replaced by `tail`.
Shape priv_replace_tail(const Tensor &t, int k, std::initializer_list<int64_t> tail);

Tensor priv_stack_columns(const Tensor &T);

/// The vectors T (..., r c) as matrices (..., r, c), read column by column.
Tensor priv_unstack_columns(const Tensor &T, int64_t rows);

Tensor priv_stack_generators(const Tensor &Gs);

Tensor priv_join(const Tensor &A, const Tensor &B);

Tensor priv_no_generators(const Tensor &C);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

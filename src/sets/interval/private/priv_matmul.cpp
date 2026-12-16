// priv_matmul - the product of two interval matrices
//
// See also: priv_matmul.h
//
// References: none (CORA cites only the dissertation of M. Althoff)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/interval/private/priv_matmul.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/private/priv_join.h"
#include "sets/interval/private/priv_times.h"

#include <cstdint>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sum along axis -2 nested to the right, a(0) + (a(1) + (... + (a(n-1) + 0))): a backend's
/// own sum may add in another order, which the enclosure does not contain; the seed 0 turns a sum
/// of negative zeros into 0.
Tensor aux_nested_sum(const Tensor &t) {
    const int64_t n = t.size(-2);
    Tensor acc = t.slice(-2, n - 1, n);
    acc = acc + acc.zeros_like();
    for (int64_t k = n - 2; k >= 0; --k) {
        acc = t.slice(-2, k, k + 1) + acc;
    }
    return acc.squeeze(-2);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval priv_matmul(const Interval &A, const Interval &B) {
    // 1. the bounds of A (..., m, n) as matrices (an interval is a column)
    const Tensor a = priv_matrix_bounds(A, false), b = priv_matrix_bounds(A, true);
    // 2. the bounds of B (..., n, p) as matrices
    const Tensor c = priv_matrix_bounds(B, false), d = priv_matrix_bounds(B, true);
    // 3. all products (i, k, j) of an entry of A and one of B, as in a matrix product
    const auto [lo, hi] =
        priv_times(a.expand_dims(-1), b.expand_dims(-1), c.expand_dims(-3), d.expand_dims(-3));
    // 4. the sums over k
    const Tensor low = aux_nested_sum(lo), high = aux_nested_sum(hi);
    // 5. an interval B gives an interval
    if (B.elem_rank() == 1) {
        return {low.squeeze(-1), high.squeeze(-1)};
    }
    // 6. else an interval matrix
    return Interval::matrix(low, high);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

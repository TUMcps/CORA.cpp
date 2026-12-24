// priv_offset_ratios - the offsets of points from rows, in units of a bound of their rounding error
//
// r = v / e with v = a x - b as computed and a threshold e: r > 1 proves a x > b, r < -1 a x < b.
// For a matrix product whose entries are sums of n products (not Strassen's), in any order, with or
// without fused operations, subnormal numbers kept or flushed to zero. SumTree.sign_of_filter
// proves it for e = k m + d: N = n + 1 terms, m the computed sum of the |a_j| |x_j| and |b|, u =
// eps / 2, k = 2 N u, 64 N u <= 1, d >= 8 N eta. The absolute error eta = t (3 + max |a_j| + max
// |x_j|) of an operation, t the least normal number, covers numbers read or written as zero: a
// factor costs its term at most t |x_j| or t |a_j|, a result t, two operands of an addition 2 t.
// One eta for the cloud is faster than one per point; it matters only beside coordinates near
// 1e300.
//
// Syntax:
//           Tensor r = priv_offset_ratios(A, b, x);
//
// Inputs:
//           A - the rows (rows, n)
//           b - the offsets (rows)
//           x - points (N, n) in double precision
//
// Outputs:
//           r - (N, rows) in double precision, NaN where the offset overflows; without a gradient
//
// See also: priv_contains_points

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA decides in floating point, up to a tolerance
// CORALean: Global/Float/SumTreeFilter.lean (SumTree.sign_of_filter)
// CORA.cpp: coracpp/polytope/contains_exact

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "sets/polytope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_offset_ratios(const Tensor &A, const Tensor &b, const Tensor &x) {
    // 1. the terms of a sum, u and the least normal number
    const double N = double(A.size(1) + 1), u = machine_eps(x.dtype()) / 2;
    const double t = least_normal(x.dtype());
    // 2. the rows in the precision of the points, as columns
    const Tensor At = A.detach().to(x.dtype()).matrix_transpose(), Aa = At.abs(), xa = x.abs();
    const Tensor c = b.detach().to(x.dtype());
    // 3. d, twice 8 N eta for its own rounding
    const Tensor d = (xa.max() + Aa.max() + 3.0) * (16 * N * t);
    // 4. e = (2 m) (N u) + d: 2 m overflows before v does, e is infinite then and r is 0 or NaN
    const Tensor e = (xa.matmul(Aa * 2.0) + c.abs() * 2.0) * (N * u) + d;
    // 5. the offsets in units of e, rounded beyond 1 only if v > e
    return (x.matmul(At) - c).divide(e);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

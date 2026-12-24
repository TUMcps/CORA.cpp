// priv_offset_ratios - the offsets of points from rows, in units of a bound of their rounding error
//
// r = v / e, v = a x - b as computed, e a bound of its error: r > 1 proves a x > b, r < -1 a x < b.
// For a matrix product whose entries are sums of n products (not Strassen's), in any order, with or
// without fused operations, subnormal numbers kept or flushed to zero. u = eps / 2, m the least
// normal number, N = n + 2, N eps < 1/8, T = |a| |x| + |b|, L = sum |a_j| + sum |x_j|:
// 1. v errs by n + 1 roundings of T, m |x_j| or m |a_j| per flushed entry and m per flushed result
// (n products, n sums) and b: below 1.07 (N u T + m L + 2 N m).
// 2. s = 2 ((|a| + w) (|x| + w) + |b| + w), w = 4 m / eps, is at least 2 (T + w L + w) but for n +
// 4 roundings and 2 n flushes (2 n m < w / 16): computed at least 1.5 (T + w L + w).
// 3. e = N u s is at least 1.49 N u T + 2.98 N m (L + 1): more than the error, and normal.
// 4. r rounds beyond 1 only if v > e. An overflow in v is one in s, and r is 0 or NaN.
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
//
// References:
//    [1] N. J. Higham. "Accuracy and Stability of Numerical Algorithms", 2nd edition, SIAM, 2002.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA decides in floating point, up to a tolerance
// CORA.cpp: coracpp/polytope/contains_exact

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "sets/polytope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_offset_ratios(const Tensor &A, const Tensor &b, const Tensor &x) {
    // 1. the numbers w and N u
    const double eps = machine_eps(x.dtype());
    const double w = 4 * least_normal(x.dtype()) / eps, Nu = double(A.size(1) + 2) * (eps / 2);
    // 2. the rows in the precision of the points, as columns
    const Tensor At = A.detach().to(x.dtype()).matrix_transpose();
    const Tensor c = b.detach().to(x.dtype());
    // 3. the bound e = N u s
    const Tensor e = ((x.abs() + w).matmul((At.abs() + w) * 2.0) + (c.abs() + w) * 2.0) * Nu;
    // 4. the offsets in units of it
    return (x.matmul(At) - c).divide(e);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

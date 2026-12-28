// priv_norm_ub - an upper bound of the Euclidean norm of the points of a zonotope
//
// For the generators G, one per row, the largest |G'u|^2 over |u| <= 1 entry by entry is at most
// sum_i d_i for every d with diag(d) - G G' psd; the least such sum is the bound [1], at most pi /
// 2 times the largest value [2]. The d of the solver is made safe: with the most negative
// eigenvalue -e of diag(d) - G G' the bound is sum_i d_i + m e for the m generators.
//
// Syntax:
//           double r = priv_norm_ub(G);
//           std::vector<double> d = priv_norm_ub_dual(G);
//
// Inputs:
//           G - generators (m, n) of a zonotope of center 0, one per row
//
// Outputs:
//           r - at least the norm of every point of the zonotope
//           d - the safe d of the bound (m)
//
// See also: Zonotope::norm, Ellipsoid::contains, priv_norm_exact
//
// References:
//    [1] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.
//    [2] Y. Nesterov. "Semidefinite relaxation and nonconvex quadratic optimization", Optimization
//        Methods and Software 9, 1998, pp. 141-160.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Adrian Kulmburg
// CORA: contSet/@zonotope/private/priv_norm_ub.m
// CORA: contSet/@ellipsoid/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<double> priv_norm_ub_dual(const Tensor &G) {
    // 1. the number of generators
    const int64_t m = G.shape()[0];
    // 2. nothing to add: the origin
    if (G.numel() == 0 || G.abs().max().item() == 0.0) {
        return std::vector<double>(std::size_t(m), 0.0);
    }
    // 3. the variables, one per generator
    const Tensor products = G.matmul(G.matrix_transpose());
    SemidefVariables v(G, m);
    const Tensor d = v.matrix(1, m), I = G.eye_like(m);
    // 4. the program
    const SemidefProgResult r =
        semidefprog_optimal(v.minimize(d.sum(-1, true), {{d.multiply(I) - v.constant(products)}}));
    // 5. made safe by the most negative eigenvalue
    const Tensor best = SemidefVariables::value(d, r);
    const double below = (best.multiply(I) - products).eigh().first.min().item();
    // 6. on every entry
    return (best + std::max(0.0, -below)).data();
}

double priv_norm_ub(const Tensor &G) {
    // 1. the dual solution
    const std::vector<double> d = priv_norm_ub_dual(G);
    // 2. the bound
    return std::sqrt(std::accumulate(d.begin(), d.end(), 0.0));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

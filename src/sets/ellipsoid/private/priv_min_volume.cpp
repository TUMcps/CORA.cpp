// priv_min_volume - the ellipsoid of least volume around points
//
// The points p_i of R^k are lifted to z_i = (p_i, 1). The ellipsoid of least volume around them is
// the cut at height 1 of the least one around +-z_i with the center 0 [1], whose program has one
// linear row per point:
//
//           max log det M   s.t.   z_i' M z_i <= 1 for all i.
//
// With the blocks M = [M11, m; m', w] the center is c = -M11^-1 m, and the shape matrix M11^-1 is
// scaled so that the farthest point lies on the boundary: every point is inside, whatever the
// accuracy of the solver.
//
// Syntax:
//           auto [Q, c] = priv_min_volume(points);
//
// Inputs:
//           points - points (k, p), one per column, with the affine hull R^k
//
// Outputs:
//           Q - shape matrix (k, k)
//           c - center (k, 1)
//
// Guarantee: outer
//
// See also: Ellipsoid::enclose_points
//
// References:
//    [1] L. G. Khachiyan. "Rounding of polytopes in the real number model of computation",
//        Mathematics of Operations Research 21(2), 1996, pp. 307-320.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/ellipsoid/volume_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstdint>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The matrix M (k + 1, k + 1) of the least ellipsoid z' M z <= 1 around the points Y (k, p),
/// lifted to z = (y, 1).
Tensor aux_least(const Tensor &Y) {
    // the lifted points as rows (p, k + 1)
    const int64_t k = Y.shape()[0], p = Y.shape()[1];
    const Tensor Z = Tensor::concat({Y, Y.ones_like({1, p})}, 0).matrix_transpose();
    // z' M z is linear in the entries of M
    SemidefVariables v(Y, (k + 1) * (k + 2) / 2);
    const Tensor M = v.symmetric(k + 1);
    SemidefProg program = v.minimize({}, {{M, 1.0}});
    const Tensor values = Z.matmul(M).multiply(Z).sum(-1);
    program.Aineq = values.slice(0, 1, program.n + 1).matrix_transpose();
    program.bineq = Y.ones_like({p});
    return SemidefVariables::value(M, semidefprog_optimal(program));
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_min_volume(const Tensor &points) {
    // 1. the points in coordinates of spread 1
    const Tensor mean = points.mean(1, true);
    const HullFrame frame = priv_hull_frame(mean, points - mean);
    const Tensor Y = frame.N.matmul(points - mean);
    // 2. the program
    const int64_t k = points.shape()[0];
    const Tensor rows = aux_least(Y).slice(0, 0, k);
    // 3. the cut at height 1: its shape and center
    const Tensor M11 = rows.slice(1, 0, k), shape = M11.pinv();
    const Tensor c = shape.matmul(rows.slice(1, k, k + 1)).negative(), offset = Y - c;
    // 4. scaled to the farthest point
    const double reach = M11.matmul(offset).multiply(offset).sum(0).max().item();
    // 5. back to the coordinates of the points
    return {priv_congruence(frame.M, shape * reach), mean + frame.M.matmul(c)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

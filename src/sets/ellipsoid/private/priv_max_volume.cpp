// priv_max_volume - the ellipsoid of greatest volume inside a bounded polytope
//
// For E = { B u + d | |u| <= 1 } and the halfspaces a_i' x <= b_i the program is [1]
//
//           max log det B   s.t.   |B a_i| <= b_i - a_i' d for all i,
//
// each row the matrix inequality [t I, B a_i; (B a_i)', t] psd, t = b_i - a_i' d. It is solved in
// the coordinates of a frame of the affine hull, where rows that hold the hull with equality drop
// out. B is scaled about the center until E touches a row: E lies in the polytope whatever the
// accuracy of the solver.
//
// Syntax:
//           Ellipsoid E = priv_max_volume(A, b, frame, tol);
//
// Inputs:
//           A - normals of the halfspaces (m, n), one per row
//           b - offsets (m)
//           frame - the affine hull of the polytope and coordinates in which its extent is about 1
//           tol - tolerance of the ellipsoid
//
// Outputs:
//           E - the ellipsoid, flat where the polytope is
//
// Guarantee: inner
//
// See also: Polytope::ellipsoid, Zonotope::ellipsoid, priv_hull_frame
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex Optimization", Cambridge University Press, 2004,
//        Sec. 8.4.2.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann, Mark Wetzlinger
// CORA: contSet/@polytope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows in the coordinates of the frame, normals of length 1, without those constant there.
std::pair<Tensor, Tensor> aux_rows(const Tensor &A, const Tensor &b, const HullFrame &frame) {
    const Tensor inside = A.matmul(frame.M);
    const Tensor length = inside.square().sum(1, true).sqrt();
    const Tensor size = A.square().sum(1, true).sqrt() * frame.M.square().sum().sqrt().item();
    const std::vector<double> l = length.data(), s = size.data();
    std::vector<int64_t> kept;
    for (std::size_t i = 0; i < l.size(); ++i) {
        if (l[i] > numerics::kIndependentRow * s[i]) {
            kept.push_back(int64_t(i));
        }
    }
    const Tensor offset = b.expand_dims(-1) - A.matmul(frame.origin);
    return {inside.divide(length).take(kept, 0), offset.divide(length).take(kept, 0)};
}

/// The center d and the matrix B of the greatest ellipsoid { B u + d | |u| <= 1 } in the rows
/// normals y <= offsets.
std::pair<Tensor, Tensor> aux_greatest(const Tensor &normals, const Tensor &offsets) {
    const int64_t r = normals.shape()[1];
    SemidefVariables v(normals, r * (r + 1) / 2 + r);
    const Tensor B = v.symmetric(r), d = v.matrix(r, 1);
    std::vector<SemidefBlock> blocks = {{B, 1.0}};
    // one matrix inequality per row
    for (int64_t i = 0; i < normals.shape()[0]; ++i) {
        const Tensor a = normals.slice(0, i, i + 1);
        const Tensor t = v.constant(offsets.slice(0, i, i + 1)) - a.matmul(d);
        const Tensor Ba = B.matmul(a.matrix_transpose());
        blocks.push_back(
            {block_matrix({{t.multiply(a.eye_like(r)), Ba}, {Ba.matrix_transpose(), t}})});
    }
    const SemidefProgResult best = semidefprog_optimal(v.minimize({}, blocks));
    return {SemidefVariables::value(d, best), SemidefVariables::value(B, best)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid priv_max_volume(const Tensor &A, const Tensor &b, const HullFrame &frame, double tol) {
    // 1. the rows in the coordinates of the hull
    const auto [normals, offsets] = aux_rows(A, b, frame);
    // 2. the program
    const auto [d, B] = aux_greatest(normals, offsets);
    // 3. scaled until it touches the first row
    const Tensor reach = normals.matmul(B).square().sum(1, true).sqrt();
    const Tensor inner = B * (offsets - normals.matmul(d)).divide(reach).min().item();
    // 4. back to the space
    return frame.lift(d, inner.matmul(inner.matrix_transpose()), tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

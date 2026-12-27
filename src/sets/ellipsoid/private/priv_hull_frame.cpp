// priv_hull_frame - coordinates in which a volume program is well scaled, and its containment rows
//
// Volumes keep their order under an invertible map, so an ellipsoid of extreme volume can be found
// in any coordinates of the affine hull of its data. The frame maps the hull to R^r and gives the
// data a spread of about 1 in every direction, which the semidefinite solver needs for thin or flat
// ellipsoids. The set { c + G u | |u| <= 1 } lies in the unit ball if and only if for some lambda
//
//           [ I    c           G        ]
//           [ c'   1 - lambda  0        ]  psd,
//           [ G'   0           lambda I ]
//
// the S-procedure [1], linear in c, G and lambda.
//
// Syntax:
//           HullFrame F = priv_hull_frame(origin, columns);
//           Ellipsoid E = F.lift(q, Q, tol);
//           Tensor B = priv_ball_block(v, c, G, lambda);
//
// Inputs:
//           origin - a point of the hull (n, 1)
//           columns - directions that span the hull (n, m)
//           q - center in the coordinates (r, 1)
//           Q - shape matrix in the coordinates (r, r)
//           tol - tolerance of the ellipsoid
//           v - the variables of the program
//           c - affine center (n + 1, r, 1)
//           G - affine generators (n + 1, r, m)
//           lambda - affine scalar (n + 1, 1, 1)
//
// Outputs:
//           F - the frame
//           E - the ellipsoid in the space
//           B - the affine matrix that must be psd
//
// See also: priv_or_ellipsoid_oa, priv_and_ellipsoid_ia
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex Optimization", Cambridge University Press, 2004.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/ellipsoid/volume_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Ellipsoid HullFrame::lift(const Tensor &q, const Tensor &Q, double tol) const {
    // 1. the image under x = origin + M y
    return {(origin + M.matmul(q)).squeeze(-1), priv_congruence(M, Q), tol};
}

HullFrame priv_hull_frame(const Tensor &origin, const Tensor &columns) {
    // 1. the directions of the hull and the spread along them
    const auto usv = columns.svd();
    const int64_t r = columns.matrix_rank();
    // 2. those that count
    const Tensor U = usv[0].slice(1, 0, r), s = usv[1].slice(0, 0, r);
    // 3. x = origin + U diag(s) y
    return {origin, U.multiply(s.matrix_transpose()), U.matrix_transpose().divide(s)};
}

Tensor priv_ball_block(const SemidefVariables &v, const Tensor &c, const Tensor &G,
                       const Tensor &lambda) {
    // 1. the identity of the center and the zeros
    const int64_t r = G.shape()[1], m = G.shape()[2];
    const Tensor I = v.constant(G.eye_like(r)), none = v.constant(G.zeros_like({1, m}));
    // 2. the matrix
    return block_matrix(
        {{I, c, G},
         {c.matrix_transpose(), v.constant(G.ones_like({1, 1})) - lambda, none},
         {G.matrix_transpose(), none.matrix_transpose(), lambda.multiply(G.eye_like(m))}});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

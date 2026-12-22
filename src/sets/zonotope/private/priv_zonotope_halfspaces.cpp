// priv_zonotope_halfspaces - the halfspaces C x <= d whose intersection is the zonotope
//
// The exact form of the zonotope as a polytope: the facet normals of the cross products of the
// generators with both signs and the support values as offsets; a zonotope without generators is
// its box; a degenerate one (singular values up to twice numerics::kDegenerateZonotope) is the
// facets of its projection onto the span of the generators, in the rotated frame of the singular
// vectors, plus two halfspaces per flat direction.
//
// Syntax:
//           auto [C, d] = priv_zonotope_halfspaces(Z);
//
// Inputs:
//           Z - a single zonotope
//
// Outputs:
//           C - the normals as rows (k, n)
//           d - the offsets (k, 1)
//
// See also: priv_zonotope_facet_normals, Zonotope::unite
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Computing reachable sets of hybrid systems using a
//        combination of zonotopes and polytopes", Nonlinear Analysis: Hybrid Systems 4(2), 2010.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: contSet/@zonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The halfspaces +-C0 x <= +-C0 c + sum|C0 G| of the facet normals C0 of a full-dimensional
/// zonotope, the normals in the reverse of the order of the facet normals.
std::pair<Tensor, Tensor> aux_full_dim(const Zonotope &Z) {
    const Tensor &c = Z.center().expand_dims(-1), &G = Z.generators().matrix_transpose();
    const Tensor facets = priv_zonotope_facet_normals(Z);
    std::vector<int64_t> reversed(std::size_t(facets.shape()[0]));
    for (std::size_t i = 0; i < reversed.size(); ++i) {
        reversed[i] = int64_t(reversed.size() - 1 - i);
    }
    const Tensor C0 = facets.take(reversed, 0);
    const Tensor shift = C0.matmul(c), spread = C0.matmul(G).abs_sum();
    return {Tensor::concat({C0, C0.negative()}, 0),
            Tensor::concat({shift + spread, shift.negative() + spread}, 0)};
}

/// The box of a point: +-I x <= +-c.
std::pair<Tensor, Tensor> aux_point(const Tensor &c) {
    const Tensor I = c.eye_like(c.shape()[0]);
    return {Tensor::concat({I, I.negative()}, 0), Tensor::concat({c, c.negative()}, 0)};
}

/// The halfspaces of a degenerate zonotope (center c (n, 1), generators G (n, m), neither without
/// generators nor full-dimensional): the facets of its projection onto the span of the generators,
/// in the rotated frame of the singular vectors, plus two halfspaces per flat direction.
std::pair<Tensor, Tensor> aux_degenerate(const Tensor &c, const Tensor &G, int64_t n, int64_t m) {
    // the rotated frame U' x, whose last coordinates are flat
    const Tensor padded = m < n ? Tensor::concat({G, G.zeros_like({n, n - m})}, -1) : G;
    const auto svd = padded.svd();
    const Tensor &U = svd[0];
    const std::vector<double> s = svd[1].data();
    int64_t span = 0; // the singular values come in descending order
    while (span < n && s[span] > 2 * numerics::kDegenerateZonotope) {
        ++span;
    }
    if (span == 0) {
        return aux_point(c);
    }
    const Tensor Ut = U.matrix_transpose();
    const Tensor rows = Ut.slice(0, 0, span), flat = U.slice(1, span, n).matrix_transpose();
    const auto [Cs, ds] =
        aux_full_dim(Zonotope(rows.matmul(c).squeeze(-1), rows.matmul(G).matrix_transpose()));
    const Tensor shift = flat.matmul(c);
    return {Tensor::concat({Cs.matmul(rows), flat, flat.negative()}, 0),
            Tensor::concat({ds, shift, shift.negative()}, 0)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_zonotope_halfspaces(const Zonotope &Z_in) {
    // 1. no halfspaces of NaN: they would be those of a point
    priv_check_finite(Z_in);
    // 2. the zonotope without zero generators
    const Zonotope Z = Z_in.compact("zeros", 0.0);
    // 3. the center as a column and the generators as columns
    const Tensor &c = Z.center().expand_dims(-1), &G = Z.generators().matrix_transpose();
    // 4. the dimension and the number of generators
    const int64_t n = Z.dim(), m = G.shape().back();
    // 5. without generators the zonotope is a point
    if (m == 0) {
        return aux_point(c);
    }
    // 6. a full-dimensional zonotope has the facets of its cross products
    if (G.matrix_rank(numerics::kDegenerateZonotope) == n) {
        return aux_full_dim(Z);
    }
    // 7. a degenerate one: the facets of its projection, and two halfspaces per flat direction
    return aux_degenerate(c, G, n, m);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

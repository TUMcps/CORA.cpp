// priv_zonotope_halfspaces_flat - the halfspaces of a degenerate zonotope
//
// A degenerate zonotope (singular values up to twice numerics::kDegenerateZonotope count as zero)
// is the facets of its projection onto the span of the generators, in the rotated frame of the
// singular vectors, plus two halfspaces per flat direction. Numerical: no proof covers the frame of
// the singular vectors.
//
// Syntax:
//           auto [C, d] = priv_zonotope_halfspaces_flat(c, G);
//
// Inputs:
//           c - center (n, 1)
//           G - generators as columns (n, m), m >= 1
//
// Outputs:
//           C - the normals as rows (k, n)
//           d - the offsets (k, 1)
//
// See also: priv_zonotope_halfspaces

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/zonotope/flat_halfspaces

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of singular values (in descending order) above twice the threshold of a flat
/// direction.
int64_t aux_span_size(const std::vector<double> &s, int64_t n) {
    int64_t span = 0;
    while (span < n && s[span] > 2 * numerics::kDegenerateZonotope) {
        ++span;
    }
    return span;
}

/// The box of a point: +-I x <= +-c.
std::pair<Tensor, Tensor> aux_point(const Tensor &c) {
    const Tensor I = c.eye_like(c.shape()[0]);
    return {Tensor::concat({I, I.negative()}, 0), Tensor::concat({c, c.negative()}, 0)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_zonotope_halfspaces_flat(const Tensor &c, const Tensor &G) {
    // 1. the rotated frame U' x, whose last coordinates are flat
    const int64_t n = G.shape()[0], m = G.shape().back();
    const auto svd = (m < n ? Tensor::concat({G, G.zeros_like({n, n - m})}, -1) : G).svd();
    // 2. the dimension of the span
    const int64_t span = aux_span_size(svd[1].data(), n);
    // 3. no span: a point
    if (span == 0) {
        return aux_point(c);
    }
    // 4. the facets of the projection onto the span
    const Tensor rows = svd[0].matrix_transpose().slice(0, 0, span);
    const auto [Cs, ds] = priv_zonotope_halfspaces_full(
        Zonotope(rows.matmul(c).squeeze(-1), rows.matmul(G).matrix_transpose()));
    // 5. and two halfspaces per flat direction
    const Tensor flat = svd[0].slice(1, span, n).matrix_transpose(), shift = flat.matmul(c);
    return {Tensor::concat({Cs.matmul(rows), flat, flat.negative()}, 0),
            Tensor::concat({ds, shift, shift.negative()}, 0)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

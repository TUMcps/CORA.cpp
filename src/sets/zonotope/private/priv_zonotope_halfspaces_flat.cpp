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

// CORA authors: Niklas Kochdumper, Matthias Althoff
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


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_zonotope_halfspaces_flat(const Tensor &c, const Tensor &G) {
    const int64_t n = G.shape()[0], m = G.shape().back();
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
        const Tensor I = c.eye_like(n);
        return {Tensor::concat({I, I.negative()}, 0), Tensor::concat({c, c.negative()}, 0)};
    }
    const Tensor Ut = U.matrix_transpose();
    const Tensor rows = Ut.slice(0, 0, span), flat = U.slice(1, span, n).matrix_transpose();
    const auto [Cs, ds] = priv_zonotope_halfspaces_full(
        Zonotope(rows.matmul(c).squeeze(-1), rows.matmul(G).matrix_transpose()));
    const Tensor shift = flat.matmul(c);
    return {Tensor::concat({Cs.matmul(rows), flat, flat.negative()}, 0),
            Tensor::concat({ds, shift, shift.negative()}, 0)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// priv_gain_sdp - the gains of a strip intersection that minimize a size of the result
//
// "svd" takes the gain of least sum of singular values of the generators H = [(I - L C) G,
// L diag(phi)], "radius" that of least ball_radius(H) = min(sum |h_j|_2, |sum |h_j||_2). The sum of
// singular values is min (tr W1 + tr W2) / 2 over [[W1, H], [H', W2]] psd. Each of the two radius
// bounds is convex in L, so the smaller of their two least values is the optimum. All are solved as
// semidefinite programs. Every gain gives an enclosure; only the size depends on the solver.
//
// Syntax:
//           Tensor L = priv_gain_sdp(Z, C, phi, gain);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           C - the rows of the strips (p, n)
//           phi - the widths of the strips, a column (p, 1)
//           gain - what the gain makes least:
//             "svd"      the sum of the singular values of the generators
//             "radius"   the radius of the ball around the set
//
// Outputs:
//           L - the gain (n, p)
//
// See also: Zonotope::intersect_strip
//
// References:
//    [1] A. Alanwar, J. J. Rath, H. Said, M. Althoff. "Distributed set-based observers using
//        diffusion strategies", Journal of the Franklin Institute, 2023.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators [(I - L C) G, L diag(phi)] (n, q) of the result as an affine matrix of the gain.
Tensor aux_generators(const SemidefVariables &v, const Tensor &L, const Tensor &G, const Tensor &C,
                      const Tensor &phi) {
    return Tensor::concat({v.constant(G) - L.matmul(C.matmul(G)), L.matmul(phi.diag())}, -1);
}

/// [[t I, h], [h', t]], psd exactly if |h|_2 <= t.
Tensor aux_cone(const Tensor &t, const Tensor &h, const Tensor &identity) {
    return block_matrix({{t.multiply(identity), h}, {h.matrix_transpose(), t}});
}

/// The gain of least sum of singular values.
Tensor aux_gain_svd(const Tensor &G, const Tensor &C, const Tensor &phi) {
    const int64_t n = G.shape()[0], p = C.shape()[0], q = G.shape()[1] + p;
    SemidefVariables v(G, n * p + n * (n + 1) / 2 + q * (q + 1) / 2);
    const Tensor L = v.matrix(n, p), H = aux_generators(v, L, G, C, phi);
    const Tensor W1 = v.symmetric(n), W2 = v.symmetric(q);
    const Tensor cost = (W1.diagonal().sum(-2, true) + W2.diagonal().sum(-2, true)) * 0.5;
    const SemidefProgResult r = semidefprog_optimal(
        v.minimize(cost, {{block_matrix({{W1, H}, {H.matrix_transpose(), W2}}), 0.0}}));
    return SemidefVariables::value(L, r);
}

/// The gain of least sum of the lengths of the generators.
Tensor aux_gain_lengths(const Tensor &G, const Tensor &C, const Tensor &phi) {
    const int64_t n = G.shape()[0], p = C.shape()[0], q = G.shape()[1] + p;
    SemidefVariables v(G, n * p + q);
    const Tensor L = v.matrix(n, p), H = aux_generators(v, L, G, C, phi), t = v.matrix(q, 1);
    std::vector<SemidefBlock> blocks;
    blocks.reserve(std::size_t(q));
    for (int64_t j = 0; j < q; ++j) {
        blocks.push_back(
            {aux_cone(t.slice(-2, j, j + 1), H.slice(-1, j, j + 1), G.eye_like(n)), 0.0});
    }
    const SemidefProgResult r = semidefprog_optimal(v.minimize(t.sum(-2, true), std::move(blocks)));
    return SemidefVariables::value(L, r);
}

/// The gain of least length of the radius of the interval enclosure: U >= |H|, r >= |sum U|_2.
Tensor aux_gain_box(const Tensor &G, const Tensor &C, const Tensor &phi) {
    const int64_t n = G.shape()[0], p = C.shape()[0], q = G.shape()[1] + p;
    const int64_t count = n * p + n * q + 1;
    SemidefVariables v(G, count);
    const Tensor L = v.matrix(n, p), H = aux_generators(v, L, G, C, phi), U = v.matrix(n, q);
    const Tensor r = v.scalar();
    SemidefProg program = v.minimize(r, {{aux_cone(r, U.sum(-1, true), G.eye_like(n)), 0.0}});
    // the rows H - U <= 0 and -H - U <= 0: the coefficients of the variables, then the constants
    const Tensor rows =
        Tensor::concat({H - U, H.negative() - U}, -2).reshape({count + 1, 2 * n * q});
    program.Aineq = rows.slice(0, 1, count + 1).matrix_transpose();
    program.bineq = rows.slice(0, 0, 1).reshape({2 * n * q}).negative();
    return SemidefVariables::value(L, semidefprog_optimal(program));
}

/// The gain by its programs.
Tensor aux_gain(const Zonotope &Z, const Tensor &C, const Tensor &phi, const std::string &gain) {
    // 1. no gradient through the programs
    const Tensor G = Z.generators().matrix_transpose();
    if (G.requires_grad() || C.requires_grad() || phi.requires_grad()) {
        CORA_FAIL(Error::not_supported,
                  "the gain of '" + gain + "' solves a program without a gradient; detach");
    }
    // 2. the sum of singular values
    if (gain == "svd") {
        return aux_gain_svd(G, C, phi);
    }
    // 3. the radius: the better of the gains of its two bounds
    const Tensor lengths = aux_gain_lengths(G, C, phi), box = aux_gain_box(G, C, phi);
    const auto radius = [&](const Tensor &L) {
        const Tensor H = Tensor::concat({G - L.matmul(C.matmul(G)), L.matmul(phi.diag())}, -1);
        return Zonotope(Z.center(), H.matrix_transpose()).ball_radius().item();
    };
    return radius(lengths) <= radius(box) ? lengths : box;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_gain_sdp(const Zonotope &Z, const Tensor &C, const Tensor &phi,
                     const std::string &gain) {
    // 1. the gain by its programs
    return aux_gain(Z, C, phi, gain);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

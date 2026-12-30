// observe_oracle_testing - what the certificate tests of the set-based observers share

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace test::observe {

using cora::machine_eps;
using cora::Tensor;
using cora::sets::Zonotope;

/// VolMin-B's choice for the strip (c1 (1, n), phi): the generator of the candidate of least
/// det(G G'), -1 for the zonotope itself, as Zonotope::intersect_strip's "bravo" picks it.
inline int64_t bravo_choice(const Zonotope &Z, const Tensor &c1, const Tensor &phi) {
    const Tensor G = Z.generators().matrix_transpose();
    const int64_t n = Z.dim(), m = G.shape().back();
    const Tensor along = c1.matmul(G);
    const double limit = 1e10 * machine_eps(G.dtype());
    const std::vector<double> a = along.data();
    const auto volume = [&](const Tensor &Gk) {
        return m < n ? 0.0 : Gk.svd()[1].square().prod(-2).item();
    };
    // the candidate of each generator that crosses the strip, against the least volume so far
    double least = volume(G);
    int64_t best = -1;
    for (int64_t j = 0; j < m; ++j) {
        if (!(std::abs(a[j]) > limit)) {
            continue;
        }
        const Tensor gj = G.slice(-1, j, j + 1), aj = along.slice(-1, j, j + 1);
        const Tensor shifted = G - gj.matmul(along.divide(aj));
        const Tensor at_j = G.arange_like(m).equal(G.full_like({1}, double(j))).reshape({1, m});
        const Tensor T =
            Tensor::where(at_j, gj.multiply(phi.divide(aj)).broadcast_to(G.shape()), shifted);
        const double vol = volume(T);
        if (vol < least) {
            least = vol;
            best = j;
        }
    }
    return best;
}

/// VolMin-A's gains (n, p) of the strips of the rows of C, the half-widths sigma and the
/// measurement y (p): each by the linear program of Zonotope::intersect_strip's "alamo-volume",
/// from the zonotope that the strips before it have cut.
inline Tensor volume_gains(Zonotope Z, const Tensor &C, const Tensor &sigma, const Tensor &y) {
    std::vector<Tensor> gains;
    for (int64_t i = 0; i < C.shape()[0]; ++i) {
        const Tensor Ci = C.slice(0, i, i + 1), si = sigma.slice(0, i, i + 1);
        gains.push_back(cora::sets::priv_gain_alamo_volume(Z, Ci, si.expand_dims(-1)));
        Z = Z.intersect_strip(Ci, si, y.slice(0, i, i + 1), gains.back());
    }
    return Tensor::concat(gains, 1);
}

} // namespace test::observe

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// prob_zonotope_testing - what the tests of the probabilistic zonotope share
//
// Syntax:
//           ProbZonotope P = test::example_prob_zonotope();
//           ProbZonotope P = test::random_prob_zonotope(rng, n);
//           Tensor x = test::on_ellipsoid(P, m, rng);
//
// Sets:
//           the example is CORA's: the means Z1 = [10 1 -2; 0 1 1] (center and generators as
//           columns) and the probabilistic generators G = [0.6 1.2; 0.6 -1.2]
//
// See also: testing.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace test {

/// CORA's example: Sigma = G G' = [1.8 -1.08; -1.08 1.8].
inline cora::sets::ProbZonotope example_prob_zonotope() {
    const cora::sets::Zonotope Z(vec({10.0, 0.0}), cora::Tensor({{1.0, 0.0}, {-2.0, 1.0}}));
    return {Z, cora::Tensor({{0.6, 0.6}, {1.2, -1.2}})};
}

/// A random probabilistic zonotope of n dimensions: n generators of the means and n + 1
/// probabilistic ones, standard normal entries.
inline cora::sets::ProbZonotope random_prob_zonotope(cora::Rng &rng, int n) {
    std::vector<double> c(n), G(n * n), g((n + 1) * n);
    rng.normal(c.data(), c.size(), 1.0);
    rng.normal(G.data(), G.size(), 1.0);
    rng.normal(g.data(), g.size(), 1.0);
    const cora::sets::Zonotope Z(vec(c), cora::Tensor::from_data(G, {n, n}));
    return {Z, cora::Tensor::from_data(g, {n + 1, n})};
}

/// A point on the m-sigma ellipsoid of the law at the center: c + m G' u, |u| = 1 with the
/// generators G (rows), so that x' Sigma^-1 x = m^2 around c.
inline cora::Tensor on_ellipsoid(const cora::sets::ProbZonotope &P, double m, cora::Rng &rng) {
    std::vector<double> u = random_direction(rng, static_cast<int>(P.dim()));
    double norm = 0;
    for (const double x : u) {
        norm += x * x;
    }
    for (double &x : u) {
        x /= std::sqrt(norm);
    }
    const cora::Tensor U = cora::Tensor::from_data(u, {1, P.dim()});
    return P.center() + U.matmul(P.generators()).squeeze(0) * m;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //

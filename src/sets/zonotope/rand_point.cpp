// rand_point - random points of a zonotope
//
// Syntax:
//           P = Z.rand_point();
//           P = Z.rand_point(num_samples);
//           P = Z.rand_point(num_samples, rng);
//           P = Z.rand_point(num_samples, type);
//           P = Z.rand_point(num_samples, type, rng);
//
// Inputs:
//           Z - a zonotope with center c (..., n) and m generators G
//           num_samples - the number of points, optional (default 1)
//           rng - the random number generator, optional (default: a fresh Rng(kSeed)); its
//             seed makes the points repeatable
//           type - which points are drawn:
//             "standard" (default)     c + G b with b ~ U[-1, 1]^m
//             "extreme"                c + G b with b in {-1, 1}^m
//             "boundary"               on a random facet, n - 1 factors b ~ U[-1, 1]
//             "radius"                 a boundary point moved to the center, denser there
//             "uniform"                random factors for a parallelotope, else a billiard walk
//             "uniform:hitAndRun"      uniform on chords of random directions
//             "uniform:billiardWalk"   paths that the boundary reflects
//             "uniform:ballWalk"       small random steps
//             "gaussian"               normally distributed (rand_point_gaussian)
//
// Outputs:
//           P - the points as rows (..., N, n), N = num_samples; of a matrix zonotope the matrices
//             (..., N, r, c)
//
// See also: Interval::rand_point, LinearSys::simulate_random
//
// References:
//    [1] R. L. Smith. "Efficient Monte Carlo procedures for generating points uniformly
//        distributed over bounded regions", Operations Research, 1984.
//    [2] B. T. Polyak, E. N. Gryazina. "Billiard walk - a new sampling algorithm for control and
//        optimization", IFAC Proceedings Volumes, 2014.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Adrian Kulmburg, Severin Prenitzer
// CORA: contSet/@zonotope/randPoint_.m
// CORA: matrixSet/@matZonotope/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_rand_point.h"
#include "sets/zonotope/private/priv.h"
#include "sets/zonotope/private/priv_stacking.h"

#include "cora/global/rng.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Factors -----------------------------------------------------------------------------------------

/// The points of a fresh generator Rng(kSeed): the same at each call.
Tensor aux_fresh_points(const Zonotope &S, int64_t num_samples, const std::string &type) {
    Rng rng(kSeed);
    return S.rand_point(num_samples, type, rng);
}

/// The factors b, one column per point, (..., m, num_samples); the batch dimensions are those of G.
Tensor aux_factors(const Tensor &like, const Tensor &G, int64_t num_samples, Rng &rng,
                   bool extreme) {
    std::vector<int64_t> shape = G.shape();
    shape[shape.size() - 2] = shape.back();
    shape.back() = num_samples;
    int64_t count = 1;
    for (const int64_t d : shape) {
        count *= d;
    }

    std::vector<double> b(count);
    rng.uniform(b.data(), b.size(), -1.0, 1.0);
    if (extreme) {
        for (double &v : b) {
            v = v < 0.0 ? -1.0 : 1.0; // snap to the corners
        }
    }
    return Tensor::like(like, b, shape);
}


// Boundary and uniform points ---------------------------------------------------------------------

/// A flat zonotope: its zonotope Z of dimension k in the basis X (n, k) of its span, and its
/// center; a full-dimensional one has the axes as its basis.
struct Spanned {
    Zonotope Z;
    Tensor X;
};

/// The zonotope without zero generators, about the origin, in a basis of its span.
Spanned aux_spanned(const Tensor &c, const Tensor &G) {
    const Zonotope Z = Zonotope(c.zeros_like(), G).compact("zeros", 0.0);
    const auto [full, basis] = Z.is_full_dim_subspace();
    if (full) {
        return {Z, c.eye_like(c.numel())};
    }
    return {Z.linear_map(basis.matrix_transpose()), basis};
}

/// The factors of a point on a random facet of Z, whose generators span R^k: k - 1 random ones
/// between their ends, the others at the end that is farthest along the normal.
std::vector<double> aux_facet_factors(const HostZonotope &H, Rng &rng) {
    const auto k = std::size_t(H.n), m = std::size_t(H.m);
    while (true) {
        const std::vector<std::size_t> face = priv_random_subset(m, k - 1, rng);
        std::vector<double> Q(k * (k - 1));
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t j = 0; j + 1 < k; ++j) {
                Q[i * (k - 1) + j] = H.G[i * m + face[j]];
            }
        }
        const std::vector<double> normal = priv_zonotope_cross(Q, H.n);
        const double side = rng.uniform(0.0, 1.0) > 0.5 ? -1.0 : 1.0;
        if (std::all_of(normal.begin(), normal.end(), [](double x) { return x == 0.0; })) {
            continue; // dependent generators span no facet
        }
        std::vector<double> factors(m);
        for (std::size_t j = 0; j < m; ++j) {
            double along = 0.0;
            for (std::size_t i = 0; i < k; ++i) {
                along += normal[i] * H.G[i * m + j];
            }
            factors[j] = along * side < 0.0 ? -1.0 : 1.0;
        }
        for (const std::size_t j : face) {
            factors[j] = rng.uniform(-1.0, 1.0);
        }
        return factors;
    }
}

/// num_samples points on facets, as rows; with `radius` moved to the center by u^(1/k), u uniform.
Tensor aux_facet_points(const Tensor &c, const Tensor &G, int64_t num_samples, bool radius,
                        Rng &rng) {
    const auto [Z, X] = aux_spanned(c, G);
    const int64_t k = Z.dim();
    if (Z.nr_generators() == 0) {
        return c.expand_dims(0).tile({num_samples, 1});
    }
    const HostZonotope H = priv_host_zonotope(Z);
    std::vector<double> factors;
    for (int64_t s = 0; s < num_samples; ++s) {
        std::vector<double> b = aux_facet_factors(H, rng);
        const double scale = radius ? std::pow(rng.uniform(0.0, 1.0), 1.0 / double(k)) : 1.0;
        for (const double x : b) {
            factors.push_back(scale * x);
        }
    }
    const Tensor B = Tensor::like(c, factors, {num_samples, H.m});
    return c + B.matmul(Z.generators()).matmul(X.matrix_transpose());
}

/// num_samples uniform points as rows: random factors of independent generators, else a walk.
Tensor aux_uniform_points(const Tensor &c, const Tensor &G, const std::string &type,
                          int64_t num_samples, Rng &rng) {
    const Zonotope Z = Zonotope(c, G).compact("zeros", 0.0);
    const Tensor columns = Z.generators().matrix_transpose();
    if (type == "uniform" && Z.nr_generators() <= Z.dim() &&
        (Z.nr_generators() == 0 ||
         columns.matrix_rank(numerics::kDegenerateZonotope) == Z.nr_generators())) {
        return Z.rand_point(num_samples, "standard", rng);
    }
    const Tensor start = Z.rand_point(1, "standard", rng).squeeze(0);
    return priv_walk_points(ConZonotope(Z), start,
                            type == "uniform" ? "uniform:billiardWalk" : type, num_samples, rng);
}

/// num_samples points on the boundary, drawn from there to the center, or uniform, as rows.
Tensor aux_single_points(const Tensor &c, const Tensor &G, const std::string &type,
                         int64_t num_samples, Rng &rng) {
    if (c.ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  "the type '" + type + "' supports a single zonotope, not a batch");
    }
    if (type == "boundary" || type == "radius") {
        return aux_facet_points(c, G, num_samples, type == "radius", rng);
    }
    return aux_uniform_points(c, G, type, num_samples, rng);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Zonotope::rand_point(int64_t num_samples, const std::string &type, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rand_point(num_samples, type,
                              {"boundary", "radius", "uniform", "uniform:hitAndRun",
                               "uniform:billiardWalk", "uniform:ballWalk", "gaussian"});
    }

    // 1. random points
    return rand_point_impl(num_samples, rng, type);
}

Tensor Zonotope::rand_point(int64_t num_samples, const std::string &type) const {
    // 1. the points of a fresh generator
    return aux_fresh_points(*this, num_samples, type);
}

Tensor Zonotope::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. standard points
    return rand_point_impl(num_samples, rng, "standard");
}

Tensor Zonotope::rand_point_impl(int64_t num_samples, Rng &rng, const std::string &type) const {
    // 1. a matrix zonotope: points of the stacked set, read back as matrices
    if (elem_rank_ == 2) {
        const Tensor points = stacked().rand_point_impl(num_samples, rng, type);
        return priv_unstack_columns(points, c_.size(-2));
    }
    // 2. columns: center and generators, drawn in this order
    const Tensor c = c_.expand_dims(-1), G = G_.matrix_transpose();
    // 3. standard: c + G b with factors in [-1, 1], as rows (..., num_samples, n)
    if (type == "standard") {
        return (c + G.matmul(aux_factors(c, G, num_samples, rng, false))).matrix_transpose();
    }
    // 4. extreme: c + G b with factors at the ends, as rows (..., num_samples, n)
    if (type == "extreme") {
        return (c + G.matmul(aux_factors(c, G, num_samples, rng, true))).matrix_transpose();
    }
    // 5. the other types, of a single zonotope
    return type == "gaussian" ? rand_point_gaussian(num_samples, 0.7, rng)
                              : aux_single_points(c_, G_, type, num_samples, rng);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

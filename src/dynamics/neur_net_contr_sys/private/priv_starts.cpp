// priv_starts - the start points of the simulated runs that lie in the initial set
//
// A sample is computed as center plus generators and may lie ulps outside of its set. The starts
// of a box are clamped inside its bounds, by a margin above the rounding of its center and radius;
// those of any other set are drawn 2^-40 towards its center. Neither proves membership: a run is a
// witness only if the exact containment test holds its start, and from a polynomial zonotope only
// if the set is its zonotope.
//
// Syntax:
//           auto [x0, u] = priv_random_starts(sys, X0, U, num_samples, 0.5, rng);
//           Tensor y = priv_inward_starts(X0, x0);
//           bool ok = priv_in_initial_set(X0, y.slice(0, j, j + 1).squeeze(0));
//
// Inputs:
//           sys - the closed loop
//           X0 - the initial set
//           U - the input set, if the system has external inputs
//           num_samples - the number of start points
//           rng - the draws
//           x0 - sampled start points (N, n)
//           y - start points in the set (N, n)
//
// Outputs:
//           x0 - the start points (N, n)
//           u - the inputs (N, ne), if the system has external ones
//           y - the start points moved into the set (N, n)
//           ok - whether the point is in the set
//
// See also: priv_falsify, priv_confirmed, verify.cpp

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA simulates the samples as they are.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/neur_net_contr_sys/private/priv_starts.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The start points: the corners of the set first, then inner points, as rows (N, n).
Tensor aux_start_points(const Zonotope &X0, int64_t num_samples, double fraction_vertices,
                        Rng &rng) {
    const int64_t corners =
        static_cast<int64_t>(std::round(fraction_vertices * double(num_samples)));
    std::vector<Tensor> starts;
    if (corners > 0) {
        starts.push_back(X0.rand_point(corners, "extreme", rng));
    }
    if (num_samples > corners) {
        starts.push_back(X0.rand_point(num_samples - corners, "standard", rng));
    }
    return Tensor::concat(starts, -2);
}

/// The points clamped into the box Z, inside its bounds by the rounding of center, radius and sum.
Tensor aux_clamped(const sets::HostZonotope &Z, const Tensor &x0) {
    std::vector<double> lo(Z.c), hi(Z.c);
    for (int64_t i = 0; i < Z.n; ++i) {
        double r = 0;
        for (int64_t k = 0; k < Z.m; ++k) {
            r += std::abs(Z.G[std::size_t(i * Z.m + k)]);
        }
        const double c = Z.c[std::size_t(i)];
        const double margin = double(Z.m + 4) * machine_eps() * (std::abs(c) + r);
        // a side that is flat up to the margin keeps the center
        if (margin < r) {
            lo[std::size_t(i)] = c - r + margin;
            hi[std::size_t(i)] = c + r - margin;
        }
    }
    return x0.maximum(Tensor::like(x0, lo, {Z.n})).minimum(Tensor::like(x0, hi, {Z.n}));
}

/// Whether the exponents are one factor, which no earlier generator has; marks it used.
bool aux_own_factor(const std::vector<int> &exponents, std::vector<bool> &used) {
    int factors = 0;
    for (std::size_t j = 0; j < exponents.size(); ++j) {
        if (exponents[j] == 0) {
            continue;
        }
        if (exponents[j] != 1 || used[j] || ++factors > 1) {
            return false;
        }
        used[j] = true;
    }
    // a constant moves the center, which rounds
    return factors == 1;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, std::optional<Tensor>>
priv_random_starts(const NeurNetContrSys &sys, const Zonotope &X0, const std::optional<Zonotope> &U,
                   int64_t num_samples, double fraction_vertices, Rng &rng) {
    // 1. the start points: corners first, then inner points
    Tensor x0 = aux_start_points(X0, num_samples, fraction_vertices, rng);
    // 2. the inputs from their set, if the system has any
    std::optional<Tensor> u =
        sys.num_external_inputs() > 0
            ? std::optional<Tensor>(U->rand_point(num_samples, "standard", rng))
            : std::nullopt;
    return {std::move(x0), std::move(u)};
}

Tensor priv_inward_starts(const Zonotope &X0, const Tensor &x0) {
    // 1. the initial set on the host
    const sets::HostZonotope Z = sets::priv_host_zonotope(X0);
    // 2. a box clamps
    if (sets::priv_is_axis_box(Z)) {
        return aux_clamped(Z, x0);
    }
    // 3. any other set: towards the center
    const Tensor &c = X0.center();
    return c + (x0 - c) * (1.0 - std::ldexp(1.0, -40));
}

bool priv_in_initial_set(const Zonotope &X0, const Tensor &start) {
    // 1. the point as a zonotope without generators
    const sets::HostZonotope point{X0.dim(), 0, start.data(), {}};
    // 2. the exact test of the box or of the facets
    const std::optional<std::vector<double>> inside =
        sets::priv_contains_exactly(X0, {point}, sets::ContainsRoute::exact);
    return inside && inside->front() == 1.0;
}

bool priv_is_its_zonotope(const PolyZonotope &X0) {
    // 1. every dependent generator is one factor, and no factor serves two
    std::vector<bool> used(std::size_t(X0.num_factors()), false);
    // 2. each generator in turn
    for (const std::vector<int> &exponents : X0.exponents()) {
        if (!aux_own_factor(exponents, used)) {
            return false;
        }
    }
    // 3. none refused
    return true;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

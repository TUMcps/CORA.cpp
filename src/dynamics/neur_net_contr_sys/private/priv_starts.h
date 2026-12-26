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

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <utility>

namespace cora::dynamics {

/// num_samples start points of X0 (N, n), corners first, and inputs from U (N, ne) if the system
/// has external ones.
std::pair<Tensor, std::optional<Tensor>> priv_random_starts(const NeurNetContrSys &sys,
                                                            const sets::Zonotope &X0,
                                                            const std::optional<sets::Zonotope> &U,
                                                            int64_t num_samples,
                                                            double fraction_vertices, Rng &rng);

/// The points x0 (N, n) moved into the set X0: clamped into a box, else drawn to its center.
Tensor priv_inward_starts(const sets::Zonotope &X0, const Tensor &x0);

/// Whether the point (n) is in X0 as in exact arithmetic; false where no exact test decides.
bool priv_in_initial_set(const sets::Zonotope &X0, const Tensor &start);

/// Whether X0 is its zonotope: no dependent factor multiplies another or appears twice.
bool priv_is_its_zonotope(const sets::PolyZonotope &X0);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

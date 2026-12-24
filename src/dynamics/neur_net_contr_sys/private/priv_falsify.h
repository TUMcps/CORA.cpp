// priv_falsify - a simulated run that violates a specification, confirmed by a reach
//
// See also: priv_falsify.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the falsification of verify, a suggestion with no guarantee
// CORA.cpp: coracpp/neurNetContrSys/falsify_runs

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace cora::dynamics {

/// Whether the window of the specification holds the sampled time t, up to 1e-9.
bool priv_sampled_in_window(const TimedSpecification &spec, double t);

/// The first run that violates a specification at a sampled time: its index (-1 if none) and
/// the sample.
std::pair<int64_t, std::size_t> priv_violating_run(const TimedSpecifications &specs,
                                                   const Trajectory &traj);

/// num_samples random start points of X0 (N, n), corners first, and inputs from U (N, ne) if the
/// system has external ones.
std::pair<Tensor, std::optional<Tensor>> priv_random_starts(const NeurNetContrSys &sys,
                                                            const sets::Zonotope &X0,
                                                            const std::optional<sets::Zonotope> &U,
                                                            int64_t num_samples,
                                                            double fraction_vertices, Rng &rng);

/// The sampled start points x0 (N, n) of the initial set X0 moved into it: a point is computed as
/// center plus generators, so it may lie ulps outside. A box clamps them inside its bounds, by a
/// margin above the rounding of its center and radius; any other set draws them 2^-40 towards its
/// center. Neither proves membership: priv_in_initial_set does.
Tensor priv_inward_starts(const sets::Zonotope &X0, const Tensor &x0);

/// Whether the point (n) is in the initial set as in exact arithmetic; false where no exact test
/// decides.
bool priv_in_initial_set(const sets::Zonotope &X0, const Tensor &start);

/// Whether X0 is its zonotope: no dependent factor multiplies another or appears twice.
bool priv_is_its_zonotope(const sets::PolyZonotope &X0);

/// Whether the reach from the start of a violating run, without the specification, does not verify
/// them either.
bool priv_confirmed(const NeurNetContrSys &sys, const Tensor &start,
                    const std::optional<sets::Zonotope> &U, double t_final,
                    const ClosedLoopOptions &options, const TimedSpecifications &specs);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

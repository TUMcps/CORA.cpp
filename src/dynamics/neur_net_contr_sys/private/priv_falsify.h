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

/// Whether the reach from the start of a violating run does not verify the specifications (and did
/// not explode): the confirmation of those that priv_confirmed does not cover.
bool priv_unverified(const NeurNetContrSys &sys, const Tensor &start,
                     const std::optional<sets::Zonotope> &U, double t_final,
                     const ClosedLoopOptions &options, const TimedSpecifications &specs);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// trajectory_analyzer - the constructor of an analyzer of atomic propositions on a trajectory
//
// Stores the propositions and the trajectories. Raises Error::wrong_input_in_constructor for
// trajectories without states or with fewer than two time points.
//
// Syntax:
//           TrajectoryAnalyzer a(aps, traj);
//
// Inputs:
//           aps - the atomic propositions by name
//           traj - the simulated trajectories, at least two time points
//
// Outputs:
//           a - the analyzer
//
// See also: trajectory_analyzer.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/trajectoryAnalyzer.m:trajectoryAnalyzer
// CORALean: Specification/TrajectoryAnalyzer/TrajectoryAnalyzer.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/trajectory_analyzer.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/atomic_proposition.h"

#include <map>
#include <string>
#include <utility>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for trajectories without states or with fewer than two time points.
void aux_check_inputs(const dynamics::Trajectory &traj) {
    if (!(traj.x().has_value() && traj.t().size() >= 2)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the trajectories need states at two time points at least");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

TrajectoryAnalyzer::TrajectoryAnalyzer(std::map<std::string, AtomicProposition> aps,
                                       dynamics::Trajectory traj)
    : aps_(std::move(aps)), traj_(std::move(traj)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(traj_);
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

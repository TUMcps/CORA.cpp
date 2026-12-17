// trajectory_analyzer - the Boolean signals of atomic propositions along a simulated trajectory
//
// A proposition is true over [t_l, t_{l+1}) if it holds at the point of time t_l in its location
// (the point is taken constant until the next time; a simulation makes no claim between its
// points). The last cell is closed at the final time. The analyzer is the counterpart of
// ReachSetAnalyzer for a simulation, whose signals are then evaluated as Boolean signals
// (Stl::evaluate_signal).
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
// See also: reach_set_analyzer.h, atomic_proposition.h, trajectory.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/trajectoryAnalyzer.m
// CORALean: Specification/TrajectoryAnalyzer/TrajectoryAnalyzer.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"

#include <cstdint>
#include <map>
#include <string>

namespace cora::specification {

/// Evaluates atomic propositions along a simulated trajectory.
class TrajectoryAnalyzer {
  public:
    // Construction --------------------------------------------------------------------------------

    /// The analyzer of the propositions aps on traj; Error::wrong_input_in_constructor without
    /// states or with fewer than two time points.
    TrajectoryAnalyzer(std::map<std::string, AtomicProposition> aps, dynamics::Trajectory traj);


    // Basic ---------------------------------------------------------------------------------------

    /// The atomic propositions by name.
    const std::map<std::string, AtomicProposition> &aps() const noexcept { return aps_; }

    /// The simulated trajectories.
    const dynamics::Trajectory &trajectory() const noexcept { return traj_; }


    // Operations ----------------------------------------------------------------------------------

    /// The Boolean signal of each proposition along sample s of trajectory m.
    std::map<std::string, FiniteSignal<bool>> analyze(int64_t m = 0, int64_t s = 0) const;

  private:
    std::map<std::string, AtomicProposition> aps_;
    dynamics::Trajectory traj_;
};

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

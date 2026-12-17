// analyze - the Boolean signals of the atomic propositions along one simulated trajectory
//
// The signal of a proposition is true on [t_l, t_{l+1}) where it holds at the state x(m, s, l)
// in the location of that point (traj.locations(), 0 without), false elsewhere; the last cell is
// closed at the final time t_K, the duration of the signals. Taking the state at t_l for the whole
// cell is an approximation that a simulation, which makes no claim between its points, permits.
// Raises Error::wrong_value for a trajectory m or sample s out of range.
//
// Syntax:
//           sigs = a.analyze();
//           sigs = a.analyze(m);
//           sigs = a.analyze(m, s);
//
// Inputs:
//           a - the analyzer
//           m - the trajectory (0-based); optional, default: 0
//           s - the sample of the trajectory (0-based); optional, default: 0
//
// Outputs:
//           sigs - the Boolean signal of each proposition by name
//
// See also: trajectory_analyzer.h, evaluate_signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/trajectoryAnalyzer.m:analyze
// CORALean: Specification/TrajectoryAnalyzer/Operations/Analyze.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/trajectory_analyzer.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The state of sample s of trajectory m at time point l, as a vector (n).
Tensor aux_point(const Tensor &x, int64_t m, int64_t s, int64_t l) {
    return x.slice(0, m, m + 1).slice(1, s, s + 1).slice(2, l, l + 1).reshape({x.shape().back()});
}

/// The location of trajectory m at time point l; 0 without locations.
int64_t aux_location(const dynamics::Trajectory &traj, int64_t m, int64_t l) {
    if (!traj.locations()) {
        return 0;
    }
    const Tensor &L = *traj.locations();
    return std::llround(L.slice(0, m, m + 1).slice(1, l, l + 1).item());
}

/// The signal false over [0, t_end] of each proposition.
std::map<std::string, FiniteSignal<bool>>
aux_all_false(const std::map<std::string, AtomicProposition> &aps, double t_end) {
    std::map<std::string, FiniteSignal<bool>> sigs;
    for (const auto &[name, ap] : aps) {
        sigs.emplace(name, FiniteSignal<bool>({t_end}, {false}));
    }
    return sigs;
}

/// Each signal set true over the cells [t_l, t_{l+1}] whose first point satisfies its proposition.
void aux_mark_cells(const std::map<std::string, AtomicProposition> &aps,
                    const dynamics::Trajectory &traj, int64_t m, int64_t s,
                    std::map<std::string, FiniteSignal<bool>> &sigs) {
    const std::vector<double> &t = traj.t();
    for (std::size_t l = 0; l + 1 < t.size(); ++l) {
        const auto k = static_cast<int64_t>(l);
        const Tensor x = aux_point(*traj.x(), m, s, k);
        const int64_t loc = aux_location(traj, m, k);
        for (const auto &[name, ap] : aps) {
            if (ap.evaluate_point(x, loc)) {
                sigs.at(name) = sigs.at(name) | FiniteSignal<bool>::indicator(
                                                    t.back(), StlInterval(t[l], t[l + 1]));
            }
        }
    }
}


/// Raises for a trajectory or sample out of range.
void aux_check_inputs(const dynamics::Trajectory &traj, int64_t m, int64_t s) {
    if (!(m >= 0 && m < traj.num_trajectories() && s >= 0 && s < traj.num_samples())) {
        CORA_FAIL(Error::wrong_value, "trajectory " + std::to_string(m) + ", sample " +
                                          std::to_string(s) + " is out of range");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::map<std::string, FiniteSignal<bool>> TrajectoryAnalyzer::analyze(int64_t m, int64_t s) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(traj_, m, s);
    }

    // 1. every signal false over [0, t_K]
    std::map<std::string, FiniteSignal<bool>> sigs = aux_all_false(aps_, traj_.t().back());
    // 2. true over each cell whose first point satisfies the proposition
    aux_mark_cells(aps_, traj_, m, s, sigs);
    // 3. the signals by name
    return sigs;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

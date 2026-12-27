// priv_sound_reach - the hybrid reach that is proven to hold every run
//
// Every branch is a stay in a location from a bundle and an uncertain start time to the horizon or
// out of the invariant, with the jumps through the guards its sets meet. The proof
// takes sums rounded outward. It covers automata of LinearSys or of NonlinearSys flows with
// polytope regions; the reason why a problem is not one of them is given as text.
//
// Syntax:
//           std::string why = priv_sound_refusal(locations, problem, a);
//           SoundHybridReach run(locations, problem, a);
//           SoundVisit visit = run.visit(location, set, time, specs);
//
// See also: priv_reach_queue, priv_sound_flow, priv_sound_crossing

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps and guard intersections have no bound of the rounding errors
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/ReachSoundFloat.lean
// CORALean: HybridDynamics/Operations/ExprReachSoundFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/specification/specification.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_flow.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cora::dynamics {

/// The stay of one branch: its sets and jumps, and the sets of the jumps with their error boxes.
struct SoundVisit {
    LocationResult result;
    std::vector<FloatBundle> sets;
};

/// Whether the reach takes the proven steps: wherever the theorems cover the problem and the steps
/// can read its data.
bool priv_takes_sound(const std::vector<Location> &locations, const HybridReachProblem &problem,
                      const alg::HybridStandard &a);

/// Whether every specification holds on the last set over a step: a window meets its times
/// exactly, and an unsafe set of halfspaces is apart by one row from a member of the set.
bool priv_sound_specs_hold(const std::vector<specification::Specification> &specs,
                           const ReachSet<sets::Set> &R);

/// Why the theorems do not cover the problem with the options; empty if they do.
std::string priv_sound_refusal(const std::vector<Location> &locations,
                               const HybridReachProblem &problem, const alg::HybridStandard &a);

/// The visits of one run; the enclosures of a location are computed once. The automaton, the
/// problem and the options must outlive it.
class SoundHybridReach {
  public:
    SoundHybridReach(const std::vector<Location> &locations, const HybridReachProblem &problem,
                     const alg::HybridStandard &a);

    /// The initial set on the host.
    FloatBundle initial_set() const;

    /// The stay in the location from the set at the times `time`: until the horizon, a violated
    /// specification or out of the invariant, then the jumps. Raises Error::reach_set_explosion
    /// for a set that is not finite.
    SoundVisit visit(int64_t location, const FloatBundle &X0, const TimeRange &time,
                     const std::vector<specification::Specification> &specs);

    /// The Lyapunov weight of the linear flow of a location, for the oracle tests.
    const LyapunovWeight &weight(int64_t location) { return stay(location).flow->weight(); }

    /// Whether the curvature is bounded from the speed, for the oracle tests.
    bool speed() const { return curvature_ == alg::Curvature::speed; }

  private:
    /// A location on the host and the steps of its flow, built when first visited.
    struct Stay {
        SoundLocation location;
        std::unique_ptr<SoundFlow> flow;
    };
    /// The stay of a location, built once.
    Stay &stay(int64_t location);
    Stay build(std::size_t i) const;

    const std::vector<Location> *locations_;
    const HybridReachProblem *problem_;
    const alg::HybridStandard *alg_;
    alg::Curvature curvature_;
    std::vector<Stay> stays_;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

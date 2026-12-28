// hybrid_automaton - lean::HybridAutomaton, the reach loop of a hybrid automaton by CORALean
//
// The oracle's op `hybridAutomaton.reach`: CORA's loop of hybridAutomaton/reach with its queue,
// at linear flows, halfspace invariants and bare hyperplane guards, the guard intersection
// zonoGirard in the basis 'box'. Not modelled, so different from CORA: checkFlow, the swap of a
// lone hyperplane hit for the time-point set, and the specifications. The ops
// `hybridAutomaton.reachSound` and `reachSoundNonlinear`: the proven reach over zonotope bundles
// with every rounding error, at linear and at nonlinear flows.
//
// Syntax:
//           auto branches = lean::HybridAutomaton::reach(locations, 0, R0, 0, t_final, 10, 50);
//           auto sound = lean::HybridAutomaton::reach_sound(HA, problem, alg, weights, speed);
//
// Outputs:
//           branches - one branch per stay: its location, the branch that produced it and its
//             time-interval sets
//
// See also: lean/location.h, dynamics/hybrid_automaton/hybrid_automaton.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       12-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the wrapper of the oracle, CORA has no such class

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/global/oracle/location.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {
// The parts of an automaton and a reach -----------------------------------------------------------

/// A transition: the hyperplane guard, the reset x -> W x + w and the target location.
struct HybridTransition {
    /// The guard of the transition.
    cora::sets::Polytope guard;
    /// The matrix W of the reset.
    cora::Tensor W;
    /// The offset w of the reset.
    cora::Tensor w;
    /// The index of the target location.
    int64_t target;
};

/// A location: the flow with its input set, the invariant, the transitions and the time step.
struct HybridLocation {
    /// The flow of the location.
    Flow flow;
    /// The invariant of the location.
    cora::sets::Polytope invariant;
    /// The transitions that leave the location.
    std::vector<HybridTransition> transitions;
    /// The time step of the location.
    double time_step;
};

/// A stay of the analysis: its location, the branch that produced it (none for the first), its
/// time-interval sets and the lower and upper end of its start time.
struct HybridBranch {
    /// The index of the location that was visited.
    int64_t location;
    /// The index of the visit that this one follows.
    std::optional<int64_t> parent;
    /// The sets over the steps of the visit.
    std::vector<cora::sets::Zonotope> time_interval;
    /// The start time of the visit and its end.
    std::array<double, 2> t_start;
};

/// A Lyapunov weight P of A - growth I, the factor L of P - a I and a, of the flow of a location.
struct HybridWeight {
    /// The matrix P of the quadratic form (n, n).
    cora::Tensor P;
    /// The factor L of P - a I (n, n).
    cora::Tensor L;
    /// The scalar a.
    double a = 0;
    /// The growth rate.
    double growth = 0;
};

/// A stay of the proven reach: its location, the branch that produced it (none for the first), and
/// the bundles over its steps with the lower and the upper end of their times.
struct HybridSoundBranch {
    /// The index of the location that was visited.
    int64_t location;
    /// The index of the visit that this one follows.
    std::optional<int64_t> parent;
    /// The members of the set over each step; an error interval that is not zero as generators.
    std::vector<std::vector<cora::sets::Zonotope>> sets;
    /// The times of the sets.
    std::vector<std::array<double, 2>> times;
};

/// A stay of the proven reach over polynomial zonotopes, its sets and their times.
struct HybridPolyBranch {
    /// The index of the location that was visited.
    int64_t location;
    /// The index of the visit that this one follows.
    std::optional<int64_t> parent;
    /// The set over each step.
    std::vector<PolyZonotope> sets;
    /// The times of the sets.
    std::vector<std::array<double, 2>> times;
};


// The operations ----------------------------------------------------------------------------------

/// The reach loop of a hybrid automaton of CORALean.
struct HybridAutomaton {
    /// The branches in the order of analysis, from R0 in start_loc at t_start up to t_final; the
    /// transitions into final_loc (default: none) are not scanned. check_flow maps onto the
    /// op's field `checkFlow` (sent only when true; the oracle of !927 has none).
    static std::vector<HybridBranch>
    reach(const std::vector<HybridLocation> &locations, int64_t start_loc,
          const cora::sets::Zonotope &R0, double t_start, double t_final, int64_t taylor_terms,
          int64_t zonotope_order, std::optional<int64_t> final_loc = std::nullopt,
          bool check_flow = false, const std::vector<std::string> &enclose = {"box"});

    /// The same for a CORA.cpp automaton of linear flows with polytope invariants and guards, the
    /// problem and the algorithm "standard" (zonoGirard with the basis box or pca); the
    /// specifications play no part. Fails for what the op does not serve.
    static std::vector<HybridBranch> reach(const cora::dynamics::HybridAutomaton &HA,
                                           const cora::dynamics::HybridReachProblem &problem,
                                           const cora::dynamics::alg::HybridStandard &alg);

    /// CORALean's reachSoundFloat for the automaton, the problem and the algorithm: of
    /// HybridAutomaton for linear flows, each with its weight if there is one and the curvature
    /// from the speed or not, or of ExprAutomaton for nonlinear flows; at most `fuel` branches.
    static std::vector<HybridSoundBranch>
    reach_sound(const cora::dynamics::HybridAutomaton &HA,
                const cora::dynamics::HybridReachProblem &problem,
                const cora::dynamics::alg::HybridStandard &alg,
                const std::vector<std::optional<HybridWeight>> &weights = {}, bool speed = false,
                int64_t fuel = 1000);

    /// `verified` of reach_sound with specifications (HybridSoundBranch.checkFloat): every set of
    /// every branch against every specification of its location whose window meets its times.
    static bool verified_sound(const cora::dynamics::HybridAutomaton &HA,
                               const cora::dynamics::HybridReachProblem &problem,
                               const cora::dynamics::alg::HybridStandard &alg,
                               const std::vector<cora::dynamics::HybridSpecification> &specs,
                               const std::vector<std::optional<HybridWeight>> &weights = {},
                               bool speed = false, int64_t fuel = 1000);

    /// CORALean's RegionAutomaton.reachFloat for the automaton, the problem and the one algorithm
    /// of all flows (alg::Linearization or alg::Polynomialization): nonlinear flows, polytopes and
    /// level sets as regions; at most `fuel` branches.
    static std::vector<HybridPolyBranch>
    reach_sound_poly(const cora::dynamics::HybridAutomaton &HA,
                     const cora::dynamics::HybridReachProblem &problem,
                     const cora::dynamics::alg::HybridStandard &alg, int64_t fuel = 100);

    /// The locations that instant transitions enter from `start_location`, in order, and whether
    /// the last one had been left before (`hybridAutomaton.instantJumps`); targets[i] is the
    /// target of the instant transition of location i, -1 without one. A livelock makes jumps
    /// without end, else no location repeats and the last has no instant transition
    /// (`HybridAutomaton.instantJumps_spec`).
    static std::pair<std::vector<int64_t>, bool>
    instant_jumps(const std::vector<int64_t> &targets, int64_t start_location);
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //

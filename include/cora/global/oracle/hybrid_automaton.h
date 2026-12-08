// hybrid_automaton - lean::HybridAutomaton, the reach loop of a hybrid automaton by CORALean
//
// The oracle's op `hybridAutomaton.reach`: CORA's loop of hybridAutomaton/reach with its queue,
// at linear flows, halfspace invariants and bare hyperplane guards, the guard intersection
// zonoGirard in the basis 'box'. Not modelled, so different from CORA: checkFlow, the swap of a
// lone hyperplane hit for the time-point set, and the specifications.
//
// Syntax:
//           auto branches = lean::HybridAutomaton::reach(locations, 0, R0, 0, t_final, 10, 50);
//
// Outputs:
//           branches - one branch per stay: its location, the branch that produced it and its
//             time-interval sets
//
// See also: lean/location.h, hybrid_dynamics/hybrid_automaton/hybrid_automaton.h

// Authors:       Claude Sonnet 5.5
// Written:       12-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the wrapper of the oracle, CORA has no such class

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/hybrid_standard.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/oracle/location.h"
#include "cora/global/tensor/tensor.h"
#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::lean {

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
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //

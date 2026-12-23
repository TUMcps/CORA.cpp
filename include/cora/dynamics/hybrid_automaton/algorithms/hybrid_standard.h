// hybrid_standard - the "standard" algorithm of HybridAutomaton::reach
//
// In each location the algorithm of its flow runs step by step until the sets leave the invariant,
// then every hit guard is intersected and the jump taken. flow chooses that algorithm like any
// other: one for all locations or one per location, built-in or one's own, as long as it goes step
// by step (flow.h); without one, alg::Standard for a LinearSys, alg::LinParamStandard and
// alg::Linearization with taylor_terms 10 for a LinParamSys and a NonlinearSys. guard_intersect
// chooses how the guards are intersected.
//
// For the data of the lean backend the reach is the proven one, at nearest rounding, wherever its
// theorems cover the problem: polytope regions, resets x -> W x + w, alg::Standard for linear or
// alg::Linearization for nonlinear flows (tensor_order 2, error_bound loop, linear_step
// closed_form), time_point_swap on, and one zonotope in float64 without a
// gradient. Every other automaton and backend runs the guard intersections of guard_intersect,
// with the steps of alg::Standard. The result says which of the two ran (proven).
//
// Level sets, alg::Polynomialization or a polynomial start set of nonlinear flows take, on every
// backend, a proven reach over polynomial zonotopes (Linearization: error loop, closed form).
//
// Syntax:
//           sys.reach(problem, alg::HybridStandard{.time_step = {0.01}});
//           sys.reach(problem, alg::HybridStandard{.time_step = {0.01}, .flow = {flow}});
//
// Options:
//           time_step - one step size, or one per location, required; each positive and finite;
//             the last step of a stay is shorter where it does not divide the time left;
//             required
//           flow - the algorithm of the flows: none (the default of each class), one for all
//             locations, or one per location; each takes the step size of its location, its own
//             time_step stays unset or equal; default: []
//           guard_intersect - how the guards are intersected; default: ZonoGirard{}
//           check_flow - drop the sets whose flow cannot cross a guard; default: true
//           time_point_swap - a hyperplane guard that the time-point set of a step lies on is
//             crossed there: the crossing is that set, enlarged by the way of the flow in the time
//             that the crossing may be off. Only with a proof that every run crosses there: over
//             the steps around it the flow (with its inputs and uncertain parameters) keeps one
//             sign across the guard, and the distance of the set to the guard over the least speed
//             is below a step (a clock); without it, or with false, all sets that meet the guard;
//             default: true
//           guard_split - for the reach over polynomial zonotopes (level sets, polynomial steps):
//             a set that a level set guard or the flow there is not decided for is halved along its
//             longest generator, up to this depth, and every piece is tested (a guard missed by
//             every piece is missed); 0: the whole set only; 5 decides the guards of the ARCH
//             benchmarks that the whole set leaves open; >= 0; default: 5
//
// See also: hybrid_automaton.h, flow.h, standard.h, linearization.h
//
// References: none (the guard intersections cite their papers)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@hybridAutomaton/reach.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/flow.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/global/options.h"

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <variant>
#include <vector>

namespace cora::dynamics::alg {
/// The reach of a hybrid automaton with the algorithm "standard": in each location the algorithm
/// of its flow until the sets leave the invariant, then one jump per hit guard.
struct HybridStandard {
    std::vector<double> time_step;        ///< one step size, or one per location, required
    std::vector<FlowAlgorithm> flow = {}; ///< the algorithm of the flows: none, one, or one each
    GuardIntersect guard_intersect = ZonoGirard{}; ///< how the guards are intersected
    bool check_flow = true;      ///< drop the sets whose flow cannot cross a guard
    bool time_point_swap = true; ///< a guard crossed at a step is read there (if proved)
    int guard_split = 5; ///< the depth of the splitting of a set in the level set guard tests

    // the fields as Python sees them, and their checks
    static constexpr const char *name = "standard";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "HybridStandard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::HybridStandard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // one entry per member, in the order of the struct
        return std::make_tuple(
            field("time_step", &HybridStandard::time_step,
                  options::time_step.but({.min_size = 1, .example = "{0.01}"})),
            field("flow", &HybridStandard::flow),
            field("guard_intersect", &HybridStandard::guard_intersect),
            // the filter of the jumps
            field("check_flow", &HybridStandard::check_flow),
            field("time_point_swap", &HybridStandard::time_point_swap),
            field("guard_split", &HybridStandard::guard_split, options::nonnegative()));
    }

    /// Refuses the rules across options only; the limits of each option are checked by
    /// validate_options, which calls this: call that, not this, for the full check.
    void validate_across() const {
        // each flow with the step size of the locations it runs in
        for (std::size_t k = 0; k < flow.size() && !time_step.empty(); ++k) {
            flow[k].validate(time_step[std::min(k, time_step.size() - 1)]);
        }
        std::visit([](const auto &g) { validate_options(g); }, guard_intersect);
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

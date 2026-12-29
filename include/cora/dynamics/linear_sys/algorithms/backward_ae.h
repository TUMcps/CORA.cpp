// backward_ae - the algorithm "backward_ae" of LinearSys::reach_backward
//
// The minimal backward reachable set, the states x_0 that cannot avoid the target set: for every
// input u() some disturbance w() makes the state reach the target set at t_final, forall u()
// exists w(): x(t_final; x_0, u(), w()) in X_end [1, Def. 6]. The set is computed from the support
// functions of the particular solutions of the input and the disturbance, summed over the steps;
// the time-point variants give the set at -t_final, the time-interval variant one set per step.
// Choose it to find the states from which the target is unavoidable, whatever the input does.
//
// The outer set at -t_final has proven halfspaces while linear programs are checked (linprog_check,
// "auto": on the lean backend); Error::not_supported there without a proof, as for an unbounded
// target or a set without interior that is not empty.
//
// Syntax:
//           sys.reach_backward(problem, alg::BackwardAe{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the series of the particular solutions; >= 1; default: 10
//           approximation - "outer" (contains the set) or "inner" (lies in it); default: "outer"
//           time - "point" (the set at -t_final) or "interval" (one set per step, from 0; outer
//           only);
//             default: "point"
//
// See also: linear_sys.h, backward_ea.h
//
// References:
//    [1] M. Wetzlinger, M. Althoff. "Backward reachability analysis of perturbed continuous-time
//        linear systems using set propagation", arXiv:2310.19083, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timeinterval.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/global/options.h"
#include "cora/sets/set.h"

#include <string>
#include <tuple>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The backward algorithm "backward_ae": the states that cannot avoid the target: for every input
/// some disturbance reaches it, outer or inner, at the end time or per step.
struct BackwardAe {
    double time_step = 0;                ///< the step size, required
    int taylor_terms = 10;               ///< the order of the series of the particular solutions
    std::string approximation = "outer"; ///< "outer" or "inner"
    std::string time = "point";          ///< "point": the set at -t_final; "interval": per step

    /// The name of the algorithm, "backward_ae".
    static constexpr const char *name = "backward_ae";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "BackwardAe";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::BackwardAe";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &BackwardAe::time_step, options::time_step),
            field("taylor_terms", &BackwardAe::taylor_terms, options::taylor_terms),
            field("approximation", &BackwardAe::approximation,
                  options::one_of({{"outer", "the set contains the backward reachable set"},
                                   {"inner", "the set lies in the backward reachable set"}})),
            field("time", &BackwardAe::time,
                  options::one_of({{"point", "the set at -t_final"},
                                   {"interval", "one set per step (approximation outer)"}})));
    }

    /// Refuses the rules across options: no inner approximation over the time intervals.
    void validate_across() const;

    /// Raises if the problem does not fit the system or the algorithm.
    void check(const LinearSys &sys, const BackwardProblem &problem) const;

    /// The backward reachable set, in time_point (time "point") or time_interval (time
    /// "interval").
    ReachSet<sets::Set> run(const LinearSys &sys, const BackwardProblem &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

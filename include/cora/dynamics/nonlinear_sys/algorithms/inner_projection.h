// inner_projection - the algorithm "inner_projection" of NonlinearSys::reach, an inner approximation
//
// Each step encloses the states and the sensitivity J = dx(t)/dx(0) of all initial states, and
// the states of the center, by a Taylor series of the Lie derivatives with a Picard enclosure as
// remainder [1]. By the mean value theorem x(t) = x_c(t) + J (x0 - x_c) per component; a box of
// values reached for every such J is found where each component has a factor of the initial set of
// its own (Poincare-Miranda). The sets over a step hold states reached at every time of the step.
// The system must be autonomous: its inputs are zero. With projections each side of the box holds
// for its own component alone; the box as a whole is then no inner approximation of the set.
//
// Syntax:
//           ReachSet<Set> R = sys.reach(problem, alg::InnerProjection{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_order - the order of the Taylor series; >= 1; default: 3
//           projections - true: the inner ranges of the single components; default: false
//
// Guarantee: inner
//
// See also: nonlinear_sys.h, inner_minkdiff.h
//
// References:
//    [1] E. Goubault, S. Putot. "Forward inner-approximated reachability of non-linear
//        continuous systems", HSCC 2017.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/reachInner.m
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerProjection.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"

#include <string>
#include <tuple>

namespace cora::dynamics {
class NonlinearSys;
}

namespace cora::dynamics::alg {
/// The algorithm "inner_projection": boxes of the states by the mean value theorem over the
/// sensitivity of a Taylor integration.
struct InnerProjection {
    double time_step = 0;     ///< the step size, required
    int taylor_order = 3;     ///< the order of the Taylor series
    bool projections = false; ///< the inner range of each component alone instead of a box

    /// The name of the algorithm, "inner_projection".
    static constexpr const char *name = "inner_projection";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "InnerProjection";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::InnerProjection";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &InnerProjection::time_step, options::time_step),
            field("taylor_order", &InnerProjection::taylor_order, options::range(1.0, 20.0)),
            field("projections", &InnerProjection::projections));
    }

    /// Raises if the horizon, the initial set or the input set do not fit the algorithm.
    void check(const NonlinearSys &sys, const ReachProblem<sets::Polytope> &problem) const;

    /// The inner approximation, with the outer one in outer_time_point.
    ReachSet<sets::Set> run(const NonlinearSys &sys,
                            const ReachProblem<sets::Polytope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

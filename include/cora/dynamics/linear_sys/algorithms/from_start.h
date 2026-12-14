// from_start - the "from_start" algorithm of LinearSys::reach
//
// Every step is the solution of the first step mapped forward by e^{A k dt}, so that the error of
// the sets does not accumulate over the steps; the input solutions are summed and reduced to
// zonotope_order. Choose it for long horizons, where Standard enlarges the sets from step to step.
//
// Syntax:
//           sys.reach(problem, alg::FromStart{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1;
//             default: 10
//           zonotope_order - with an input set, the order the input solution is reduced to; >= 1;
//             default: 50
//
// See also: linear_sys.h, standard.h, decomposition.h
//
// References: none (CORA's fromStart cites no paper)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_fromStart.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The linear algorithm "fromStart": every step is the first step's solution mapped forward by e^{A
/// k dt}, so the error of the sets does not accumulate; the input solutions are summed and reduced.
struct FromStart {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50; ///< with an input set, the order the input solution is reduced to

    /// The name of the algorithm, "from_start".
    static constexpr const char *name = "from_start";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "FromStart";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::FromStart";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &FromStart::time_step, options::time_step),
            field("taylor_terms", &FromStart::taylor_terms, options::taylor_terms),
            field("zonotope_order", &FromStart::zonotope_order, options::zonotope_order));
    }

    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

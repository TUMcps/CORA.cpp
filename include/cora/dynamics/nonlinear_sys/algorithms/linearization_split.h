// linearization_split - the algorithm "linearization_split" of NonlinearSys::reach
//
// The steps of linearization, but a set whose linearization error exceeds max_error in some state
// is halved, and each half takes the step (and is halved again where needed) [1]. The dimension is
// the one whose half has the least error relative to max_error. The sets are the union of all
// halves, so a step time has several of them; their times are in time_point_times and
// time_interval_times.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg::LinearizationSplit{.time_step = 0.01,
//                                              .max_error = {0.01, 0.01}});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms, zonotope_order, tensor_order, error_order, intermediate_order - as
//             linearization
//           max_sets - the most sets of one step time; default: 1024
//           max_error - the largest linearization error per state (maxError), required
//
// See also: linearization.h
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/linReach.m
// CORA: contDynamics/@nonlinearSys/initReach.m
// CORA: contDynamics/@contDynamics/private/priv_select.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"

#include <tuple>
#include <vector>

namespace cora::dynamics {
class NonlinearSys;
}

namespace cora::dynamics::alg {
/// The algorithm "linearization" with sets split where the linearization error is too large.
struct LinearizationSplit {
    double time_step = 0;       ///< the step size, required
    int taylor_terms = 4;       ///< the order of the Taylor series of the linearized system
    int zonotope_order = 50;    ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 2;       ///< 2: the remainder by the Hessian; 3: by the third derivatives
    int error_order = 0;        ///< tensor_order 3: the order of the set the Hessian maps
    int intermediate_order = 0; ///< tensor_order 3: the order of the error set
    int max_sets = 1024;        ///< the most sets of one step time before the run gives up
    std::vector<double> max_error{}; ///< the largest error per state (maxError)
    /// The name of the algorithm, "linearization_split".
    static constexpr const char *name = "linearization_split";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "LinearizationSplit";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::LinearizationSplit";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &LinearizationSplit::time_step, options::time_step),
            field("taylor_terms", &LinearizationSplit::taylor_terms, options::taylor_terms),
            field("zonotope_order", &LinearizationSplit::zonotope_order, options::zonotope_order),
            field("tensor_order", &LinearizationSplit::tensor_order, options::tensor_order),
            field("error_order", &LinearizationSplit::error_order, options::error_order),
            field("intermediate_order", &LinearizationSplit::intermediate_order,
                  options::intermediate_order),
            field("max_sets", &LinearizationSplit::max_sets, options::range(1.0, 1e9)),
            field("max_error", &LinearizationSplit::max_error));
    }

    /// The reachable sets, several per step time where a set was split.
    ReachSet<> run(const NonlinearSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

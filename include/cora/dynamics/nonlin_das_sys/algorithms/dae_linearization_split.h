// dae_linearization_split - the algorithm "dae_linearization_split" of NonlinDASys::reach
//
// The steps of dae_linearization, but a set whose linearization error exceeds max_error_x in some
// state or whose w has a radius above max_error_y is halved, and each half takes the step [1].
// The dimension is the one whose half has the least error relative to these bounds. A step time has
// several sets then; their times are in time_point_times and time_interval_times.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg::DaeLinearizationSplit{.time_step = 0.01,
//                                              .max_error_x = {0.01, 0.01}});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms, zonotope_order, tensor_order, error_order, intermediate_order - as
//             linearization
//           max_sets - the most sets of one step time; default: 1024
//           max_error_x, max_error_y - the largest errors (maxError_x, maxError_y); empty: Inf
//
// See also: linearization.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinDASys/initReach.m
// CORA: contDynamics/@nonlinDASys/private/priv_select.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"

#include <tuple>
#include <vector>

namespace cora::dynamics {
class NonlinDASys;
struct DaeDecomposition;
} // namespace cora::dynamics

namespace cora::dynamics::alg {
/// The algorithm "dae_linearization" with sets split where an error is too large.
struct DaeLinearizationSplit {
    double time_step = 0;       ///< the step size, required
    int taylor_terms = 4;       ///< the order of the Taylor series of the linearized system
    int zonotope_order = 50;    ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 2;       ///< 2: the remainder by the Hessian; 3: by the third derivatives
    int error_order = 0;        ///< tensor_order 3: the order of the set the Hessian maps
    int intermediate_order = 0; ///< tensor_order 3: the order of the error set
    int max_sets = 1024;        ///< the most sets of one step time before the run gives up
    std::vector<double> max_error_x{}; ///< the largest error per state; empty: Inf
    std::vector<double> max_error_y{}; ///< the largest radius of w; empty: Inf
    /// The name of the algorithm, "dae_linearization_split".
    static constexpr const char *name = "dae_linearization_split";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "DaeLinearizationSplit";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::DaeLinearizationSplit";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &DaeLinearizationSplit::time_step, options::time_step),
            field("taylor_terms", &DaeLinearizationSplit::taylor_terms, options::taylor_terms),
            field("zonotope_order", &DaeLinearizationSplit::zonotope_order,
                  options::zonotope_order),
            field("tensor_order", &DaeLinearizationSplit::tensor_order, options::tensor_order),
            field("error_order", &DaeLinearizationSplit::error_order, options::error_order),
            field("intermediate_order", &DaeLinearizationSplit::intermediate_order,
                  options::intermediate_order),
            field("max_sets", &DaeLinearizationSplit::max_sets, options::range(1.0, 1e9)),
            field("max_error_x", &DaeLinearizationSplit::max_error_x),
            field("max_error_y", &DaeLinearizationSplit::max_error_y));
    }

    /// Raises for a decomposition, which the split does not take.
    void check(const NonlinDASys &sys, const ReachProblem<> &problem,
               const DaeDecomposition *decomposition) const;

    /// The reachable sets, several per step time where a set was split.
    ReachSet<> run(const NonlinDASys &sys, const ReachProblem<> &problem,
                   const DaeDecomposition *decomposition) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

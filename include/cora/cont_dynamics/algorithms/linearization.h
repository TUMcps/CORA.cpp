// linearization - the "linearization" algorithm of NonlinearSys::reach
//
// Each step linearizes the dynamics at the center of the set (moved half a step along the flow) and
// bounds the linearization error by the Lagrange remainder of the Taylor expansion of order
// tensor_order over the reachable set of the step, enlarged until it holds [1]. Choose it first for
// a nonlinear system: the step size is fixed by time_step; LinearizationAdaptive tunes it.
//
// Syntax:
//           sys.reach(problem, alg::Linearization{.time_step = 0.01, .tensor_order = 3});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the linearized system; >= 1; default:
//             4
//           zonotope_order - the sets are reduced to zonotope_order * n generators; >= 1; default:
//             50
//           tensor_order - 2: the remainder by the Hessian; 3: by the third derivatives; 2 or 3;
//             default: 2
//           error_order - tensor_order 3: the order of the set the Hessian maps; >= 1 (needed at
//             tensor_order 3); default: 0
//           intermediate_order - tensor_order 3: the order of the error set; >= 1 (needed at
//             tensor_order 3); default: 0
//           linear_step - the linear step of the linearized system; default: closed_form
//           error_bound - the error of tensor_order 2: see ErrorBound; default: region
//
// See also: nonlinear_sys.h, linearization_adaptive.h
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m
// CORA: contDynamics/@nonlinearSys/initReach.m
// CORA: contDynamics/@nonlinearSys/post.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/checks.h"
#include "cora/cont_dynamics/algorithms/common_options.h"
#include "cora/cont_dynamics/algorithms/error_bound.h"
#include "cora/cont_dynamics/algorithms/linear_step.h"
#include "cora/cont_dynamics/algorithms/steps.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics {
class NonlinearSys;
}

namespace cora::dynamics::alg {
/// The algorithm "lin": each step linearizes at the center of the set (moved half a step along the
/// flow) and bounds the linearization error by the Lagrange remainder of the Taylor expansion of
/// order tensor_order over the reachable set of the step, enlarged until it holds.
struct Linearization {
    double time_step = 0;       ///< the step size, required
    int taylor_terms = 4;       ///< the order of the Taylor series of the linearized system
    int zonotope_order = 50;    ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 2;       ///< 2: the remainder by the Hessian; 3: by the third derivatives
    int error_order = 0;        ///< tensor_order 3: the order of the set the Hessian maps
    int intermediate_order = 0; ///< tensor_order 3: the order of the error set
    LinearStep linear_step = LinearStep::closed_form; ///< the linear step of the linearized system
    ErrorBound error_bound = ErrorBound::region; ///< the error of tensor_order 2: see ErrorBound

    /// The name of the algorithm, "linearization".
    static constexpr const char *name = "linearization";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Linearization";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Linearization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &Linearization::time_step, options::time_step),
            field("taylor_terms", &Linearization::taylor_terms, options::taylor_terms),
            field("zonotope_order", &Linearization::zonotope_order, options::zonotope_order),
            field("tensor_order", &Linearization::tensor_order, options::tensor_order),
            field("error_order", &Linearization::error_order, options::error_order),
            field("intermediate_order", &Linearization::intermediate_order,
                  options::intermediate_order),
            field("linear_step", &Linearization::linear_step),
            field("error_bound", &Linearization::error_bound));
    }

    /// Refuses the rules across options only; the limits of each option are checked by
    /// validate_options, which calls this: call that, not this, for the full check.
    void validate_across() const {
        check_tensor_orders(type, tensor_order, error_order, intermediate_order);
    }

    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<> start(const NonlinearSys &sys, const ReachProblem<> &problem) const;
    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<sets::PolyZonotope> start(const NonlinearSys &sys,
                                    const ReachProblem<sets::PolyZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

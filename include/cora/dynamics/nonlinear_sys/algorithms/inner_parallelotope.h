// inner_parallelotope - the algorithm "inner_parallelotope" of NonlinearSys::reach, an inner approximation
//
// The outer approximation of the states of the center and of the sensitivity J = dx(t)/dx(0) of
// all initial states (the system of x and J). By the mean value theorem x(t) = x_c(t) + J (x0 -
// x_c); with the preconditioning by the inverse of the midpoint of J each component has a factor
// of the initial set of its own, and the values reached for every such J and center state form a
// parallelotope (Poincare-Miranda) [1]. For a system with inputs each of its points is reached
// under every input signal. The sets over a step hold states reached at every time of the step.
// Where no such parallelotope exists the set is empty.
//
// Syntax:
//           ReachSet<Set> R = sys.reach(problem, alg::InnerParallelotope{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the Taylor order of the outer approximation; default: 4
//           zonotope_order - the order of its sets; default: 50
//           outer_alg - "linearization" (default) or "polynomialization"
//           tensor_order - linearization: 2 or 3; default: 2
//           error_order - tensor_order 3: the order of the set the Hessian maps; default: 0
//           intermediate_order - tensor_order 3: the order of the error set; default: 0
//
// Guarantee: inner
//
// See also: nonlinear_sys.h, inner_minkdiff.h
//
// References:
//    [1] E. Goubault, S. Putot. "Robust under-approximations and application to reachability of
//        non-linear control systems with disturbances", IEEE Control Systems Letters, 2021.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/reachInner.m
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerParallelotope.m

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
/// The algorithm "inner_parallelotope": parallelotopes by the mean value theorem over the outer
/// approximation of the sensitivity.
struct InnerParallelotope {
    double time_step = 0;       ///< the step size, required
    int taylor_terms = 4;       ///< the order of the Taylor series of the outer approximation
    int zonotope_order = 50;    ///< the order of the sets of the outer approximation
    /// The algorithm of the outer approximation: "linearization" or "polynomialization".
    std::string outer_alg = "linearization";
    int tensor_order = 2;       ///< linearization: the order of the remainder, 2 or 3
    int error_order = 0;        ///< tensor_order 3: the order of the set the Hessian maps
    int intermediate_order = 0; ///< tensor_order 3: the order of the error set

    /// The name of the algorithm, "inner_parallelotope".
    static constexpr const char *name = "inner_parallelotope";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "InnerParallelotope";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::InnerParallelotope";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &InnerParallelotope::time_step, options::time_step),
            field("taylor_terms", &InnerParallelotope::taylor_terms, options::taylor_terms),
            field("zonotope_order", &InnerParallelotope::zonotope_order, options::zonotope_order),
            field("outer_alg", &InnerParallelotope::outer_alg, options::one_of("linearization|polynomialization")),
            field("tensor_order", &InnerParallelotope::tensor_order, options::tensor_order),
            field("error_order", &InnerParallelotope::error_order, options::error_order),
            field("intermediate_order", &InnerParallelotope::intermediate_order, options::intermediate_order));
    }

    /// Raises if the horizon, the initial set or the input set do not fit the algorithm.
    void check(const NonlinearSys &sys, const ReachProblem<sets::Polytope> &problem) const;

    /// The inner approximation, with the outer one in outer_time_point.
    ReachSet<sets::Set> run(const NonlinearSys &sys,
                            const ReachProblem<sets::Polytope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

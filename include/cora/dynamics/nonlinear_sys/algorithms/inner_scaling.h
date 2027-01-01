// inner_scaling - the algorithm "inner_scaling" of NonlinearSys::reach, an inner approximation
//
// The outer approximation keeps the dependency on the factors of the initial parallelotope [1],
// so the images of its faces enclose the boundary of the reachable set. The largest box of factors
// whose set (without the independent generators) meets no face image is found by contraction and
// bisection, and one point of it is proven to lie in the interior: the set of that box then lies in
// the reachable set. The result is a polynomial zonotope per selected step; where no box is proven
// it is the empty set. Inputs are constant on inp_changes + 1 equal parts of the horizon, and the
// inner approximation is that of the runs with such inputs, which the system reaches too.
//
// Syntax:
//           ReachSet<Set> R = sys.reach(problem, alg::InnerScaling{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the Taylor order of the outer approximation; default: 4
//           zonotope_order - the order of its sets; default: 50
//           outer_alg - "linearization" (default) or "polynomialization"
//           tensor_order - linearization: 2 or 3; default: 2
//           error_order - tensor_order 3: the order of the set the Hessian maps; default: 0
//           intermediate_order - tensor_order 3: the order of the error set; default: 0
//           time_step_inner - the spacing of the inner sets, a multiple of time_step; default: 0,
//             the set at t_final only
//           contractor - "linearize" (default), "forwardBackward", "polynomial", "interval", "all"
//           iterations - the contractions of each part of the domain; default: 2
//           splits - the depth of the splitting of the domain; default: 8
//           order_inner - the dependent generators are reduced to order_inner per state; default: 5
//           scale_fac - the share of the largest proven box that is returned; default: 0, all of it
//           inp_changes - the changes of the input over the horizon; default: 1
//
// See also: nonlinear_sys.h, inner_minkdiff.h
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Computing non-convex inner-approximations of reachable sets
//        for nonlinear continuous systems", CDC 2020.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/reachInner.m
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerScaling.m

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
/// The algorithm "inner_scaling": the parts of the outer approximation that meet no image of a
/// face of the initial set.
struct InnerScaling {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 4;    ///< the order of the Taylor series of the outer approximation
    int zonotope_order = 50; ///< the order of the sets of the outer approximation
    /// The algorithm of the outer approximation: "linearization" or "polynomialization".
    std::string outer_alg = "linearization";
    int tensor_order = 2;       ///< linearization: the order of the remainder, 2 or 3
    int error_order = 0;        ///< tensor_order 3: the order of the set the Hessian maps
    int intermediate_order = 0; ///< tensor_order 3: the order of the error set
    double time_step_inner = 0; ///< the spacing of the inner sets; 0: at t_final only
    /// The contraction: "linearize", "forwardBackward", "polynomial", "interval" or "all".
    std::string contractor = "linearize";
    int iterations = 2;   ///< the contractions of each part of the domain
    int splits = 8;       ///< the depth of the splitting of the domain
    int order_inner = 5;  ///< the dependent generators per state that stay
    double scale_fac = 0; ///< the share of the largest proven box; 0: all of it
    int inp_changes = 1;  ///< the changes of the input over the horizon

    /// The name of the algorithm, "inner_scaling".
    static constexpr const char *name = "inner_scaling";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "InnerScaling";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::InnerScaling";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &InnerScaling::time_step, options::time_step),
            field("taylor_terms", &InnerScaling::taylor_terms, options::taylor_terms),
            field("zonotope_order", &InnerScaling::zonotope_order, options::zonotope_order),
            field("outer_alg", &InnerScaling::outer_alg,
                  options::one_of("linearization|polynomialization")),
            field("tensor_order", &InnerScaling::tensor_order, options::tensor_order),
            field("error_order", &InnerScaling::error_order, options::error_order),
            field("intermediate_order", &InnerScaling::intermediate_order,
                  options::intermediate_order),
            field("time_step_inner", &InnerScaling::time_step_inner, options::range(0.0, 1e300)),
            field("contractor", &InnerScaling::contractor,
                  options::one_of("linearize|forwardBackward|polynomial|interval|all")),
            field("iterations", &InnerScaling::iterations, options::range(1.0, 1000.0)),
            field("splits", &InnerScaling::splits, options::range(0.0, 20.0)),
            field("order_inner", &InnerScaling::order_inner, options::range(1.0, 1000.0)),
            field("scale_fac", &InnerScaling::scale_fac, options::range(0.0, 1.0)),
            field("inp_changes", &InnerScaling::inp_changes, options::range(0.0, 1000.0)));
    }

    /// Raises if the horizon, the initial set or the input set do not fit the algorithm.
    void check(const NonlinearSys &sys, const ReachProblem<sets::Polytope> &problem) const;

    /// The inner approximation, with the outer one in outer_time_point.
    ReachSet<sets::Set> run(const NonlinearSys &sys,
                            const ReachProblem<sets::Polytope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// discrete_linearization - the "linearization" algorithm of NonlinearSysDT::reach
//
// Each step linearizes the map at the center of the set and bounds the linearization error by the
// Lagrange remainder of tensor_order; the step is the sampling time of the system. Choose it for
// every discrete-time nonlinear system: it is the one algorithm.
//
// Syntax:
//           sys.reach(problem, alg::DiscreteLinearization{});
//
// Options:
//           zonotope_order - the sets are reduced to zonotope_order * n generators; >= 1; default:
//             50
//           tensor_order - linearizes at the center of the set and bounds the linearization error
//             by the Lagrange; 2 or 3
//           error_order - the order the set is reduced to before the Hessian maps it; >= 1;
//             default: 1
//           tensor_order_output - the order of the remainder of the output equation: 2 or 3; 2 or
//             3; default: 2
//           compute_output_set - whether the output sets are computed (else the states); default:
//             true
//
// See also: nonlinear_sys_dt.h, linearization.h
//
// References: none (CORA's nonlinearSysDT cites no paper)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/reach.m
// CORA: contDynamics/@nonlinearSysDT/post.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics {
class NonlinearSysDT;
class NonlinearARX;
} // namespace cora::dynamics

namespace cora::dynamics::alg {
/// The algorithm "lin" for the discrete-time nonlinear system x(k+1) = f(x(k), u(k)): each step
/// linearizes at the center of the set and bounds the linearization error by the Lagrange
/// remainder of tensor_order; the step is the system's sampling time.
struct DiscreteLinearization {
    int zonotope_order = 50;        ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 2;           ///< the order of the remainder of the dynamics: 2 or 3
    int error_order = 1;            ///< the order the set is reduced to before the Hessian maps it
    int tensor_order_output = 2;    ///< the order of the remainder of the output equation: 2 or 3
    bool compute_output_set = true; ///< whether the output sets are computed (else the states)

    /// The name of the algorithm, "linearization".
    static constexpr const char *name = "linearization";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "DiscreteLinearization";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::DiscreteLinearization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &DiscreteLinearization::zonotope_order,
                  options::zonotope_order),
            field("tensor_order", &DiscreteLinearization::tensor_order, options::tensor_order),
            field("error_order", &DiscreteLinearization::error_order,
                  options::error_order.but({.min = 1})),
            field("tensor_order_output", &DiscreteLinearization::tensor_order_output,
                  options::tensor_order),
            field("compute_output_set", &DiscreteLinearization::compute_output_set));
    }

    /// The reachable sets of `sys` for `problem`: the states at the sampling times, with errors.
    ReachSet<> run(const NonlinearSysDT &sys, const ReachProblem<> &problem) const;

    /// The reachable outputs of the model `sys` for `problem`, by its state-space form.
    ReachSet<> run(const NonlinearARX &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

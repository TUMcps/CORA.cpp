// dae_linearization - the "linearization" algorithm of NonlinDASys::reach
//
// Every given solution (x, y, u) of x' = f, 0 = g with y continuous and y in the branch of y0_guess
// at the start is in the sets; that a solution exists is not claimed. Each step adds the
// constraint to the flow, x' = f - M g, bounds what is left of y about its linearization,
// y = y* - S (x - x*) + w, by Krawczyk's operator, and takes the proven step of the nonlinear reach
// with (w, u) as its input [1]. max_error_x bounds the linearization error per state and
// max_error_y the radius of w per algebraic variable.
//
// Syntax:
//           sys.reach(problem, alg::DaeLinearization{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - at least this order of the Taylor series of the linearized system,
//           raised
//             until the remainder is small; >= 1; default: 4
//           zonotope_order - the sets are reduced to zonotope_order * n generators; >= 1; default:
//             50
//           tensor_order - 2 only: the remainder by the Hessian over the reachable set; 2 only;
//             default: 2
//           max_error_x - the largest error per state (maxError_x); empty: Inf; default:
//           max_error_y - the largest radius of w per algebraic variable (maxError_y); default:
//
// See also: nonlin_das_sys.h, linearization.h
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Reachability analysis of nonlinear differential-algebraic
//        systems", IEEE Transactions on Automatic Control 59(2), 2014, pp. 371-383.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m
// CORA: contDynamics/@nonlinDASys/initReach.m
// CORA: contDynamics/@nonlinDASys/post.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/options.h"

#include <string>
#include <tuple>
#include <vector>

namespace cora::dynamics {
class NonlinDASys;
struct DaeDecomposition;
} // namespace cora::dynamics

namespace cora::dynamics::alg {
/// The algorithm "lin" of a differential-algebraic system [Althoff, Krogh, TAC 2014]: each step
/// takes the proven step of the nonlinear reach on x' = f - M g with what is left of y, bounded by
/// Krawczyk's operator, as an input. The sets hold every solution of the branch of y0_guess.
struct DaeLinearization {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 4;    ///< at least this order; raised until the remainder is small
    int zonotope_order = 50; ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 2;    ///< 2 only: the remainder by the Hessian over the reachable set
    std::vector<double> max_error_x{}; ///< the largest error per state (maxError_x); empty: Inf
    std::vector<double> max_error_y{}; ///< the largest radius of w per algebraic variable

    /// The name of the algorithm, "dae_linearization".
    static constexpr const char *name = "dae_linearization";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "DaeLinearization";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::DaeLinearization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &DaeLinearization::time_step, options::time_step),
            field("taylor_terms", &DaeLinearization::taylor_terms, options::taylor_terms),
            field("zonotope_order", &DaeLinearization::zonotope_order, options::zonotope_order),
            field("tensor_order", &DaeLinearization::tensor_order),
            field("max_error_x", &DaeLinearization::max_error_x),
            field("max_error_y", &DaeLinearization::max_error_y));
    }

    /// Refuses the rules across options only; the limits of each option are checked by
    /// validate_options, which calls this: call that, not this, for the full check.
    void validate_across() const {
        if (!(tensor_order == 2)) {
            CORA_FAIL(Error::not_supported,
                      std::string(type) +
                          ": only tensor_order 2 is ported (the Hessian over the "
                          "reachable set); order 3 is CORA's priv_linError_thirdOrder");
        }
    }

    /// The steps on `sys` from `problem`, with an optional decomposition into subsystems, each with
    /// the algebraic variables. They refer to `sys` and `decomposition`, which must outlive them.
    Steps<> start(const NonlinDASys &sys, const ReachProblem<> &problem,
                  const DaeDecomposition *decomposition) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

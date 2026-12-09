// dae_linearization - the "linearization" algorithm of NonlinDASys::reach
//
// Each step linearizes f and g at the center, eliminates the algebraic variables y, and bounds the
// linearization error by the second-order Lagrange remainder, enlarged from the step before's until
// it holds [1]. It is the algorithm of a differential-algebraic system; max_error_x and max_error_y
// bound the error per state and per constraint.
//
// Syntax:
//           sys.reach(problem, alg::DaeLinearization{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the linearized system; >= 1; default:
//             4
//           zonotope_order - the sets are reduced to zonotope_order * n generators; >= 1; default:
//             50
//           tensor_order - 2 only: the remainder by the Hessian over the reachable set; 2 only;
//             default: 2
//           error_order - the order of the set the Hessians map (Girard); >= 1; default: 3
//           max_error_x - the largest error per state (maxError_x); empty: Inf; default:
//           max_error_y - the largest error per constraint (maxError_y); default:
//
// See also: nonlin_das_sys.h, linearization.h
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Reachability analysis of nonlinear differential-algebraic
//        systems", IEEE Transactions on Automatic Control 59(2), 2014, pp. 371-383.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m
// CORA: contDynamics/@nonlinDASys/initReach.m
// CORA: contDynamics/@nonlinDASys/post.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/common_options.h"
#include "cora/cont_dynamics/algorithms/steps.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/options.h"

#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace cora::dynamics {
class NonlinDASys;
struct DaeDecomposition;
} // namespace cora::dynamics

namespace cora::dynamics::alg {
/// The algorithm "lin" of a differential-algebraic system [Althoff, Krogh, TAC 2014]: each step
/// linearizes f and g at the center, eliminates y, and bounds the linearization error by the
/// second-order Lagrange remainder, enlarged from the step before's until it holds.
struct DaeLinearization {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 4;    ///< the order of the Taylor series of the linearized system
    int zonotope_order = 50; ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 2;    ///< 2 only: the remainder by the Hessian over the reachable set
    int error_order = 3;     ///< the order of the set the Hessians map (Girard)
    std::vector<double> max_error_x{}; ///< the largest error per state (maxError_x); empty: Inf
    std::vector<double> max_error_y{}; ///< the largest error per constraint (maxError_y)

    /// The name of the algorithm, "dae_linearization".
    static constexpr const char *name = "dae_linearization";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "DaeLinearization";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::DaeLinearization";
    /// Marks an algorithm of the library: its system dispatches it itself, not through Custom.
    static constexpr bool built_in = true;

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &DaeLinearization::time_step, options::time_step),
            field("taylor_terms", &DaeLinearization::taylor_terms, options::taylor_terms),
            field("zonotope_order", &DaeLinearization::zonotope_order, options::zonotope_order),
            field("tensor_order", &DaeLinearization::tensor_order),
            field("error_order", &DaeLinearization::error_order,
                  options::error_order.but({.min = 1})),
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

    /// The steps of the algorithm; what start returns. A step has the algebraic variables.
    class Steps {
      public:
        /// The set before the first step.
        sets::Zonotope initial() const;
        /// The step size.
        double time_step() const;
        /// The next step, none after the last.
        std::optional<Step<>> next();

      private:
        struct Impl;
        explicit Steps(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<Impl> impl_;
        friend struct DaeLinearization;
    };

    /// The steps of the algorithm on `sys` from `problem` (initial_set, y0_guess, input_set, the
    /// input of each step, t_start, t_final) with an optional decomposition into subsystems.
    Steps start(const NonlinDASys &sys, const ReachProblem<> &problem,
                const DaeDecomposition *decomposition) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

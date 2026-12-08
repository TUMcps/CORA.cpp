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

#include "cora/cont_dynamics/algorithms/checks.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"

#include <string>
#include <tuple>
#include <vector>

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

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &DaeLinearization::time_step),
                               field("taylor_terms", &DaeLinearization::taylor_terms),
                               field("zonotope_order", &DaeLinearization::zonotope_order),
                               field("tensor_order", &DaeLinearization::tensor_order),
                               field("error_order", &DaeLinearization::error_order),
                               field("max_error_x", &DaeLinearization::max_error_x),
                               field("max_error_y", &DaeLinearization::max_error_y));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of DaeLinearization is out of its range.
inline void check_dae_linearization(const DaeLinearization &o) {
    if (!(o.tensor_order == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("DaeLinearization: only tensor_order 2 is ported (the Hessian over "
                              "the reachable set); order 3 is CORA's priv_linError_thirdOrder"));
    }
}

/// Refuses invalid values of the options.
inline void DaeLinearization::validate() const {
    // the step, the orders and the tensor order
    validate_time_step(time_step, "DaeLinearization");
    validate_order(taylor_terms, 1, "taylor_terms", "DaeLinearization");
    validate_order(zonotope_order, 1, "zonotope_order", "DaeLinearization");
    validate_order(error_order, 1, "error_order", "DaeLinearization");

    // check inputs
    Validation checks;
    if (checks.on()) {
        check_dae_linearization(*this);
    }
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

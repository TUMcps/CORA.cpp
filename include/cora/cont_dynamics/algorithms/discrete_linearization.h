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

#include "cora/cont_dynamics/algorithms/checks.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"

#include <string>
#include <tuple>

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

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &DiscreteLinearization::zonotope_order),
            field("tensor_order", &DiscreteLinearization::tensor_order),
            field("error_order", &DiscreteLinearization::error_order),
            field("tensor_order_output", &DiscreteLinearization::tensor_order_output),
            field("compute_output_set", &DiscreteLinearization::compute_output_set));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of DiscreteLinearization is out of its range.
inline void check_discrete_linearization(const DiscreteLinearization &o) {
    if (!(o.tensor_order == 2 || o.tensor_order == 3)) {
        CORA_FAIL(Error::wrong_value, "DiscreteLinearization: tensor_order must be 2 or 3, got " +
                                          std::to_string(o.tensor_order));
    }
    if (!(o.tensor_order_output == 2 || o.tensor_order_output == 3)) {
        CORA_FAIL(Error::wrong_value,
                  "DiscreteLinearization: tensor_order_output must be 2 or 3, got " +
                      std::to_string(o.tensor_order_output));
    }
}

/// Refuses invalid values of the options.
inline void DiscreteLinearization::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_discrete_linearization(*this);
    }

    // the orders of the sets, then the two tensor orders
    validate_order(zonotope_order, 1, "zonotope_order", "DiscreteLinearization");
    validate_order(error_order, 1, "error_order", "DiscreteLinearization");
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

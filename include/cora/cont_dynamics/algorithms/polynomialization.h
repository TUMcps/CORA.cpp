// polynomialization - the "polynomialization" algorithm of NonlinearSys::reach
//
// As Linearization at tensor_order 3, but the static linearization error (the Hessian at the
// expansion point) is a polynomial zonotope that keeps its dependency on the initial set; only the
// rest is enclosed [1]. Choose it when the linearization error of Linearization is too large and
// the polynomial zonotopes pay off.
//
// Syntax:
//           sys.reach(problem, alg::Polynomialization{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the linearized system; >= 1; default:
//             4
//           zonotope_order - the sets are reduced to zonotope_order * n generators; >= 1; default:
//             50
//           tensor_order - 3 only: the Hessian as a set, the third derivatives as a box; 3 only;
//             default: 3
//           error_order - the order of the sets the Hessian maps; >= 1 (needed at tensor_order 3);
//             default: 10
//           intermediate_order - the order of the error sets; >= 1 (needed at tensor_order 3);
//             default: 50
//
// See also: nonlinear_sys.h, linearization.h
//
// References:
//    [1] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.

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
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"

#include <string>
#include <tuple>

namespace cora::dynamics::alg {
/// The algorithm "poly" [Althoff, HSCC 2013] on polynomial zonotopes: as Linearization at
/// tensor_order 3, but the static linearization error (the Hessian at the expansion point) is a
/// polynomial zonotope that keeps its dependency on the initial set; only the rest is enclosed.
struct Polynomialization {
    double time_step = 0;        ///< the step size, required
    int taylor_terms = 4;        ///< the order of the Taylor series of the linearized system
    int zonotope_order = 50;     ///< the sets are reduced to zonotope_order * n generators
    int tensor_order = 3;        ///< 3 only: the Hessian as a set, the third derivatives as a box
    int error_order = 10;        ///< the order of the sets the Hessian maps
    int intermediate_order = 50; ///< the order of the error sets

    // the name and the fields, for the algorithm tables of Python and the checks
    static constexpr const char *name = "polynomialization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // every field by its name
        return std::make_tuple(field("time_step", &Polynomialization::time_step),
                               field("taylor_terms", &Polynomialization::taylor_terms),
                               field("zonotope_order", &Polynomialization::zonotope_order),
                               field("tensor_order", &Polynomialization::tensor_order),
                               field("error_order", &Polynomialization::error_order),
                               field("intermediate_order", &Polynomialization::intermediate_order));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of Polynomialization is out of its range.
inline void check_polynomialization(const Polynomialization &o) {
    if (!(o.tensor_order == 3)) {
        CORA_FAIL(Error::not_supported,
                  std::string("Polynomialization: only tensor_order 3 is ported (the Hessian as a "
                              "set); order 2 has no static error and CORA's poly needs order > 2"));
    }
}

/// Refuses invalid values of the options.
inline void Polynomialization::validate() const {
    validate_time_step(time_step, "Polynomialization");
    validate_order(taylor_terms, 1, "taylor_terms", "Polynomialization");
    validate_order(zonotope_order, 1, "zonotope_order", "Polynomialization");
    validate_tensor_orders(tensor_order, error_order, intermediate_order, "Polynomialization");

    // check inputs
    Validation checks;
    if (checks.on()) {
        check_polynomialization(*this);
    }
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

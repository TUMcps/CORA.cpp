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
#include "cora/cont_dynamics/algorithms/common_options.h"
#include "cora/cont_dynamics/algorithms/steps.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/options.h"

#include <string>
#include <tuple>

namespace cora::dynamics {
class NonlinearSys;
}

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

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Polynomialization";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Polynomialization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // every field by its name
        return std::make_tuple(
            field("time_step", &Polynomialization::time_step, options::time_step),
            field("taylor_terms", &Polynomialization::taylor_terms, options::taylor_terms),
            field("zonotope_order", &Polynomialization::zonotope_order, options::zonotope_order),
            field("tensor_order", &Polynomialization::tensor_order, options::tensor_order),
            field("error_order", &Polynomialization::error_order, options::error_order),
            field("intermediate_order", &Polynomialization::intermediate_order,
                  options::intermediate_order));
    }

    /// Refuses the rules across options only; the limits of each option are checked by
    /// validate_options, which calls this: call that, not this, for the full check.
    void validate_across() const {
        check_tensor_orders(type, tensor_order, error_order, intermediate_order);
        if (!(tensor_order == 3)) {
            CORA_FAIL(Error::not_supported,
                      std::string(type) +
                          ": only tensor_order 3 is ported (the Hessian as a set); "
                          "order 2 has no static error and CORA's poly needs order > 2");
        }
    }

    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<sets::PolyZonotope> start(const NonlinearSys &sys,
                                    const ReachProblem<sets::PolyZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

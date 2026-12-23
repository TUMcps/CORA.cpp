// polynomialization - the "polynomialization" algorithm of NonlinearSys::reach
//
// The set is a polynomial zonotope, and the static linearization error (the Hessian at the
// expansion point) stays a polynomial in the factors of the start set; only the dynamic error is
// enclosed [1], in one pass of the adaptive algorithm per step. It is CORALean's proven step, not
// CORA's with third derivatives. Choose it when the linearization error of Linearization is too
// large and the polynomial zonotopes pay off.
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
//           red_factor - the share of the width a reduction of the step may add; in (0, 1);
//             default: 1e-4
//           fuel - the rounds of the error loop of a step; >= 1; default: 100
//
// See also: nonlinear_sys.h, linearization.h
//
// References:
//    [1] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m
// CORA: contDynamics/@nonlinearSys/initReach.m
// CORA: contDynamics/@nonlinearSys/post.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <tuple>

namespace cora::dynamics {
class NonlinearSys;
}

namespace cora::dynamics::alg {
/// The algorithm "poly" [Althoff, HSCC 2013] on polynomial zonotopes: the static linearization
/// error (the Hessian at the expansion point) stays a polynomial in the factors of the start set,
/// the dynamic error is enclosed. A step is CORALean's proven pass of the adaptive algorithm.
struct Polynomialization {
    double time_step = 0;     ///< the step size, required
    int taylor_terms = 4;     ///< the order of the Taylor series of the linearized system
    int zonotope_order = 50;  ///< the sets are reduced to zonotope_order * n generators
    double red_factor = 1e-4; ///< the share of the width a reduction of the step may add
    int fuel = 100;           ///< the rounds of the error loop of a step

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
            field("red_factor", &Polynomialization::red_factor, options::open_range(0.0, 1.0)),
            field("fuel", &Polynomialization::fuel, options::fuel));
    }

    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<sets::PolyZonotope> start(const NonlinearSys &sys,
                                    const ReachProblem<sets::PolyZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

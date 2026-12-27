// param_linearization - the algorithm "param_linearization" of NonlinParamSys::reach
//
// Each step linearizes at the center of the set over all parameters at once: the constant term and
// the Jacobians become sets with one generator per parameter, and a step of the linear system whose
// matrix lies in that set, with the constant input tied to the same parameters, gives the reachable
// set. The Lagrange remainder over the step, the inputs and the parameters is added to the input,
// enlarged until it holds, or, with linear_remainder, put into the matrices: half the Hessian times
// the deviation from the expansion point bounds a further, time-varying part of the matrix.
//
// Syntax:
//           sys.reach(problem, alg::ParamLinearization{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series; >= intermediate_terms; default: 4
//           zonotope_order - the order the sets are reduced to per step; >= 1; default: 50
//           intermediate_terms - the terms of the series kept as a matrix set; >= 2; default: 2
//           linear_remainder - whether the remainder is put into the matrices; default: false
//
// See also: nonlin_param_sys.h, lin_param_standard.h, linearization.h
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008, pp. 4042-4048.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinParamSys/initReach.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics {
class NonlinParamSys;
}

namespace cora::dynamics::alg {
/// The linearization of a nonlinear system over all its parameters: each step is one of a linear
/// system whose matrix lies in a matrix zonotope with one generator per parameter.
struct ParamLinearization {
    double time_step = 0;          ///< the step size, required
    int taylor_terms = 4;          ///< the order of the Taylor series of the exponential
    int zonotope_order = 50;       ///< the sets are reduced to zonotope_order * n generators
    int intermediate_terms = 2;    ///< the terms of the series kept as a matrix zonotope
    bool linear_remainder = false; ///< whether the remainder is put into the matrices

    /// The name of the algorithm, "param_linearization".
    static constexpr const char *name = "param_linearization";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ParamLinearization";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::ParamLinearization";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &ParamLinearization::time_step, options::time_step),
            field("taylor_terms", &ParamLinearization::taylor_terms, options::taylor_terms),
            field("zonotope_order", &ParamLinearization::zonotope_order, options::zonotope_order),
            field("intermediate_terms", &ParamLinearization::intermediate_terms,
                  options::intermediate_terms),
            field("linear_remainder", &ParamLinearization::linear_remainder));
    }

    /// Refuses the rules across options only; validate_options checks each option and calls this.
    void validate_across() const {
        cora::option::check_value(type, "taylor_terms (>= intermediate_terms)",
                                  cora::option::at_least(intermediate_terms), taylor_terms);
    }

    /// The steps of the algorithm on `sys` from the sets of `problem`, which must outlive them.
    Steps<> start(const NonlinParamSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

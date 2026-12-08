// lin_param_standard - the "standard" algorithm of LinParamSys::reach
//
// The exponential of the matrix zonotope is computed to intermediate_terms as a matrix zonotope and
// to taylor_terms as interval matrices, then the sets are propagated step by step, reduced to
// zonotope_order. It is the one algorithm of a linear system whose matrix A lies in a set;
// intermediate_terms trades the dependency of the powers against the cost.
//
// Syntax:
//           sys.reach(problem, alg::LinParamStandard{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the exponential; >=
//             intermediate_terms; default: 4
//           zonotope_order - the order the sets are reduced to per step; >= 1; default: 50
//           intermediate_terms - the terms of the series kept as a matrix zonotope; >= 2; default:
//             2
//           comp_time_point - whether the sets at the step times are computed; default: true
//
// See also: lin_param_sys.h, standard.h
//
// References: none (CORA's linParamSys cites no paper)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/checks.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The reach of a linear parametric system: the exponential of the matrix set to intermediate_terms
/// as a matrix zonotope and to taylor_terms as interval matrices, then step by step.
struct LinParamStandard {
    double time_step = 0;        ///< the step size, required
    int taylor_terms = 4;        ///< the order of the Taylor series of the exponential
    int zonotope_order = 50;     ///< the order the sets are reduced to per step
    int intermediate_terms = 2;  ///< the terms of the series kept as a matrix zonotope
    bool comp_time_point = true; ///< whether the sets at the step times are computed

    /// The name of the algorithm, "standard".
    static constexpr const char *name = "standard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &LinParamStandard::time_step),
                               field("taylor_terms", &LinParamStandard::taylor_terms),
                               field("zonotope_order", &LinParamStandard::zonotope_order),
                               field("intermediate_terms", &LinParamStandard::intermediate_terms),
                               field("comp_time_point", &LinParamStandard::comp_time_point));
    }

    /// Refuses invalid values of the options.
    void validate() const {
        validate_time_step(time_step, "LinParamStandard");
        validate_order(zonotope_order, 1, "zonotope_order", "LinParamStandard");
        validate_order(intermediate_terms, 2, "intermediate_terms", "LinParamStandard");
        validate_order(taylor_terms, intermediate_terms, "taylor_terms (>= intermediate_terms)",
                       "LinParamStandard");
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

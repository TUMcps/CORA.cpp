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
//           invariant_box - tensor (2, n), lower and upper bounds; only for varying parameters:
//             time_interval then has invariant_steps further sets, and the state at every time
//             after the last of them lies in one of those further sets; Error::wrong_value is
//             raised if the box does not hold the initial set or the sets from it do not return
//             to it; default: none
//           invariant_steps - the steps after which the sets from the box return to it; >= 1 with
//             invariant_box, else 0; default: 0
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

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"

#include <optional>
#include <tuple>

namespace cora::dynamics {
class LinParamSys;
}

namespace cora::dynamics::alg {
/// The reach of a linear parametric system: the exponential of the matrix set to intermediate_terms
/// as a matrix zonotope and to taylor_terms as interval matrices, then step by step.
struct LinParamStandard {
    double time_step = 0;        ///< the step size, required
    int taylor_terms = 4;        ///< the order of the Taylor series of the exponential
    int zonotope_order = 50;     ///< the order the sets are reduced to per step
    int intermediate_terms = 2;  ///< the terms of the series kept as a matrix zonotope
    bool comp_time_point = true; ///< whether the sets at the step times are computed
    /// Varying parameters, sets for all times: the lower and upper bounds (2, n) of a box that
    /// holds the initial set and that the sets from it return to after invariant_steps steps.
    std::optional<Tensor> invariant_box = std::nullopt;
    int invariant_steps = 0; ///< the number K of those steps; >= 1 with invariant_box

    /// The name of the algorithm, "standard".
    static constexpr const char *name = "standard";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "LinParamStandard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::LinParamStandard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &LinParamStandard::time_step, options::time_step),
            field("taylor_terms", &LinParamStandard::taylor_terms, options::taylor_terms),
            field("zonotope_order", &LinParamStandard::zonotope_order, options::zonotope_order),
            field("intermediate_terms", &LinParamStandard::intermediate_terms,
                  options::intermediate_terms),
            field("comp_time_point", &LinParamStandard::comp_time_point),
            field("invariant_box", &LinParamStandard::invariant_box),
            field("invariant_steps", &LinParamStandard::invariant_steps));
    }

    /// Refuses the rules across options only; the limits of each option are checked by
    /// validate_options, which calls this: call that, not this, for the full check.
    void validate_across() const {
        cora::option::check_value(type, "taylor_terms (>= intermediate_terms)",
                                  cora::option::at_least(intermediate_terms), taylor_terms);
    }

    /// Raises if the horizon of `problem` is below one step.
    void check(const LinParamSys &sys, const ReachProblem<> &problem) const;

    /// The reachable sets of `sys` for `problem`, with time points only if comp_time_point.
    ReachSet<> run(const LinParamSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

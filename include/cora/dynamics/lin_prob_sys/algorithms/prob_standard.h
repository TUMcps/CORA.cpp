// prob_standard - the algorithm "prob_standard" of LinProbSys::reach
//
// The means take the steps of LinearSys with its "standard" algorithm. The covariance at the end of
// a step is exact up to rounding: that of the start moved by the flow plus the noise of the step.
// Over the step the means grow by what the flow moves a point of the confidence set, and the
// covariance by the noise of the whole step, so that the confidence set of every law of the step,
// at the gamma of the initial set, lies in that of the result.
//
// Syntax:
//           sys.reach(problem, alg::ProbStandard{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the steps of the means; default: 10
//           zonotope_order - the order the zonotopes of the means are reduced to; default: 50
//
// See also: lin_prob_sys.h, standard.h
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/initReach.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

#include <tuple>

namespace cora::dynamics {
class LinProbSys;
}

namespace cora::dynamics::alg {

/// The steps of a linear system with white noise: those of the means and the covariance.
struct ProbStandard {
    double time_step = 0;    ///< the step size, required
    int taylor_terms = 10;   ///< the order of the Taylor series of the steps of the means
    int zonotope_order = 50; ///< the order the zonotopes of the means are reduced to

    /// The name of the algorithm, "prob_standard".
    static constexpr const char *name = "prob_standard";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ProbStandard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::ProbStandard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &ProbStandard::time_step, options::time_step),
            field("taylor_terms", &ProbStandard::taylor_terms, options::taylor_terms),
            field("zonotope_order", &ProbStandard::zonotope_order, options::zonotope_order));
    }

    /// The steps of the algorithm on `sys` from the sets of `problem`, which must outlive them.
    Steps<sets::ProbZonotope> start(const LinProbSys &sys,
                                    const ReachProblem<sets::ProbZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

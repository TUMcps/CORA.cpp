// post - the step after a step of reach of a linear system driven by white noise
//
// The step starts from the laws at the end of the last one, whose covariance is exact.
//
// Syntax:
//           ProbStep next = sys.post(step, U, alg);
//
// Inputs:
//           sys - a linear system driven by white noise, of dimension n
//           step - a step of init_reach or post
//           U - the input set, a zonotope (m), or none for the input 0
//           alg - alg::ProbStandard, the options of reach
//
// Outputs:
//           next - the laws over the next step and at its end
//
// Guarantee: outer
//
// See also: init_reach, reach
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/algorithms/prob_standard.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_prob_sys/private/priv.h"

#include <optional>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinProbSys::post are wrong.
void aux_check_inputs(const LinProbSys &self, const ProbZonotope &R,
                      const std::optional<Zonotope> &U, const alg::ProbStandard &alg) {
    priv_check_step(self, R, U, alg);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ProbStep LinProbSys::post(const ProbStep &step, const std::optional<Zonotope> &U,
                          const alg::ProbStandard &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, step.time_point, U, alg);
    }

    // 1. the step from the end of the last one
    return priv_prob_step(*this, step.time_point, U, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

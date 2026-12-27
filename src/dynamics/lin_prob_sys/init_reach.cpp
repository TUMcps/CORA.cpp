// init_reach - the first step of reach of a linear system driven by white noise
//
// The laws over the step from the initial set and at its end; post continues from them. The
// confidence set of the result over the step holds that of every law of the step, at the gamma of
// R0.
//
// Syntax:
//           ProbStep S = sys.init_reach(R0, U, alg);
//
// Inputs:
//           sys - a linear system driven by white noise, of dimension n
//           R0 - the initial laws, a probabilistic zonotope (n)
//           U - the input set, a zonotope (m), or none for the input 0
//           alg - alg::ProbStandard, the options of reach
//
// Outputs:
//           S - the laws over the step and at its end
//
// Guarantee: outer
//
// See also: post, reach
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

/// Raises if the inputs of LinProbSys::init_reach are wrong.
void aux_check_inputs(const LinProbSys &self, const ProbZonotope &R,
                      const std::optional<Zonotope> &U, const alg::ProbStandard &alg) {
    priv_check_step(self, R, U, alg);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ProbStep LinProbSys::init_reach(const ProbZonotope &R0, const std::optional<Zonotope> &U,
                                const alg::ProbStandard &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R0, U, alg);
    }

    // 1. the step from the initial laws
    return priv_prob_step(*this, R0, U, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// init_reach - the first step of reach by the linearization over all parameters
//
// The step from the initial set with the linearization error 0 as the first guess; the sets are not
// reduced. post continues from it.
//
// Syntax:
//           ParamStep S = sys.init_reach(R0, U, P, alg);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and q parameters
//           R0 - the initial set, a zonotope (n)
//           U - the input set, a zonotope (m), or none for the input 0
//           P - the parameters, a bounded interval (q)
//           alg - alg::ParamLinearization, the options of reach
//
// Outputs:
//           S - the sets over the step and at its end, and the linearization error
//
// Guarantee: outer
//
// See also: post, reach, linearize

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinParamSys/initReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_param_sys/private/priv.h"

#include <optional>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinParamSys::init_reach are wrong.
void aux_check_inputs(const NonlinParamSys &self, const Zonotope &R,
                      const std::optional<Zonotope> &U, const Interval &P,
                      const alg::ParamLinearization &alg) {
    priv_check_step(self, R, U, P, alg);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ParamStep NonlinParamSys::init_reach(const Zonotope &R0, const std::optional<Zonotope> &U,
                                     const Interval &P, const alg::ParamLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R0, U, P, alg);
    }

    // 1. the step without an error to start from
    return priv_param_step(*this, R0, R0.center().zeros_like().expand_dims(-1), U, P, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

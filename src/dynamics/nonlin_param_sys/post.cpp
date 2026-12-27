// post - the step after a step of reach by the linearization over all parameters
//
// The step from the set at the end of the last one, whose linearization error is the first guess of
// the new one; both sets are reduced to the order of the algorithm.
//
// Syntax:
//           ParamStep next = sys.post(step, U, P, alg);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and q parameters
//           step - a step of init_reach or post
//           U - the input set, a zonotope (m), or none for the input 0
//           P - the parameters over the next step, a bounded interval (q)
//           alg - alg::ParamLinearization, the options of reach
//
// Outputs:
//           next - the sets over the next step and at its end, and the linearization error
//
// Guarantee: outer
//
// See also: init_reach, reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinParamSys/post.m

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

/// Raises if the inputs of NonlinParamSys::post are wrong.
void aux_check_inputs(const NonlinParamSys &self, const Zonotope &R,
                      const std::optional<Zonotope> &U, const Interval &P,
                      const alg::ParamLinearization &alg) {
    priv_check_step(self, R, U, P, alg);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ParamStep NonlinParamSys::post(const ParamStep &step, const std::optional<Zonotope> &U,
                               const Interval &P, const alg::ParamLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, step.time_point, U, P, alg);
    }

    // 1. the step from the end of the last one
    ParamStep next = priv_param_step(*this, step.time_point, step.error, U, P, alg);
    // 2. the set over the step, reduced
    next.time_interval = next.time_interval.reduce(alg.zonotope_order);
    // 3. the set at its end, reduced
    next.time_point = next.time_point.reduce(alg.zonotope_order);
    // 4. the step
    return next;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

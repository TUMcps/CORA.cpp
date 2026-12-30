// init_reach_input_dependence - a first step whose input shares the parameters of the matrix
//
//           x' = A(p) x + u(p) + B v(t) + c, v(t) in U
//
// Generator i of the constant input u(p) belongs to generator i of the matrix set A: both have the
// same parameter p_i in [-1, 1]. Where the parameters come from one uncertain number, as in the
// linearization of a nonlinear system, this keeps x' = p (x - 1) at rest in x = 1, which
// init_reach, whose inputs do not depend on the matrix, does not.
//
// Syntax:
//           auto [R_ti, R_tp] = sys.init_reach_input_dependence(R_init, U, u_const, alg);
//
// Inputs:
//           sys - a linear parametric system whose set A has h generators
//           R_init - the set at the start of the step, a zonotope of dimension n
//           U - the inputs v(t), a zonotope of dimension m (n without B: the state space)
//           u_const - the constant input u(p), a zonotope of dimension n with h generators
//           alg - alg::LinParamStandard, the options of init_reach
//
// Outputs:
//           R_ti - the states over the step
//           R_tp - the states at its end
//
// Guarantee: outer
//
// See also: init_reach, error_solution

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/initReach_inputDependence.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_param_sys/algorithms/lin_param_reach.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/lin_param_sys/private/priv_dependent.h"

#include <cstdint>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinParamSys::init_reach_input_dependence are wrong.
void aux_check_inputs(const LinParamSys &self, const Zonotope &R_init, const Zonotope &U,
                      const Zonotope &u_const, const alg::LinParamReach &alg) {
    validate_options(std::get<alg::LinParamStandard>(alg));
    // the sets of the states and of the inputs
    const int64_t n = self.dim(), m = self.B() ? self.input_dim() : n;
    if (!(R_init.dim() == n && u_const.dim() == n && U.dim() == m)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "R_init and u_const need the dimension " + std::to_string(n) + " and U " +
                      std::to_string(m) + ", got " + std::to_string(R_init.dim()) + ", " +
                      std::to_string(u_const.dim()) + " and " + std::to_string(U.dim()));
    }
    // one generator of the constant input per parameter
    if (!(u_const.nr_generators() == self.A().nr_generators())) {
        CORA_FAIL(Error::dimension_mismatch, "u_const needs one generator per generator of A (" +
                                                 std::to_string(self.A().nr_generators()) +
                                                 "), got " +
                                                 std::to_string(u_const.nr_generators()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Zonotope, Zonotope>
LinParamSys::init_reach_input_dependence(const Zonotope &R_init, const Zonotope &U,
                                         const Zonotope &u_const,
                                         const alg::LinParamReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R_init, U, u_const, alg);
    }

    // 1. the inputs in the state space
    const auto &a = std::get<alg::LinParamStandard>(alg);
    const Zonotope V = B_ ? U.linear_map(*B_) : U;
    // 2. the step whose constant input holds c and the center of the inputs: the rest holds 0
    const DependentStepper step(A_, u_const + (c_ + V.center()), type_, a.time_step, a.taylor_terms,
                                a.intermediate_terms);
    // 3. the states without the inputs around their center, and what those add
    const auto [over, end] = step.homogeneous(R_init);
    const Zonotope input = step.input(V - V.center());
    // 4. the sets, reduced
    return {(over + input).reduce(a.zonotope_order), (end + input).reduce(a.zonotope_order)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

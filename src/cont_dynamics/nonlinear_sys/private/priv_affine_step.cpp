// priv_affine_step - one step of the affine system of a linearization, as linReach's oneStep
//
// The affine system x' = A x + u is solved from R - x* over one step by LinearSys's block step. The
// powers of A and the blocks it computed are returned with the sets, because the solutions of the
// linearization error (particularSolution_timeVarying) of the same step reuse them. The centered
// input set and the check of a linearization error that exploded are the other two parts that the
// steps of nonlinear and of algebraic systems have in common.
//
// Syntax:
//           AffineStep s = priv_affine_step(sys, R_delta, U, u_const, time_step, taylor_terms);
//
// Inputs:
//           sys - the affine system, R_delta - the set relative to x*, U - the input set,
//           u_const - the constant input, time_step, taylor_terms - the step
//
// Outputs:
//           s - the sets over the step and at its end, the Taylor data of A and the blocks
//
// See also: priv_lin_reach, priv_dae_lin_reach, LinearSys::one_step
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.
//    [2] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/linReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_block.h"
#include "cont_dynamics/linear_sys/private/priv_steps.h"
#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cont_dynamics/nonlinear_sys/private/priv.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

AffineStep priv_affine_step(const LinearSys &sys, const Zonotope &R_delta, const Zonotope &U,
                            const Tensor &u_const, double time_step, int taylor_terms) {
    // the powers of A are shared by every solution of the step
    const int64_t n = R_delta.center().expand_dims(-1).shape()[0];
    TaylorLinSys taylor(sys.A());
    Blocks blocks = priv_one_block(n);
    const Zonotope u = Zonotope(u_const, u_const.zeros_like({0, n}));
    BlockStep step = priv_one_step(sys, taylor, blocks, R_delta, U, u, time_step, taylor_terms);
    return {std::move(taylor), std::move(blocks), std::move(step.time_interval[0]),
            std::move(step.time_point[0])};
}

std::optional<Zonotope> priv_centered_inputs(const Tensor &like, int64_t m,
                                             const std::optional<Zonotope> &U) {
    if (m == 0) {
        return std::nullopt;
    }
    return U ? *U - U->center() : Zonotope(like.zeros_like({m}), like.zeros_like({0, m}));
}

void priv_check_exploded(const Tensor &error) {
    if (priv_exploded(error)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "cora: the linearization error exploded; the reachable set grows without "
                  "bound (the time_step may be too large)");
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

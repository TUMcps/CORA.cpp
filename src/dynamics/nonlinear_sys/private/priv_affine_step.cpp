// priv_affine_step - one step of the affine system of a linearization
//
// The affine system x' = A x + u is solved from R - x* over one step by the block step of
// LinearSys. The powers of A and the blocks it computed are returned with the sets, because the
// solutions of the linearization error of the same step reuse them. The centered
// input set and the check of a linearization error that exploded are the other two parts that the
// steps of nonlinear and of algebraic systems have in common.
//
// Syntax:
//           AffineStep s = priv_affine_step(sys, R_delta, U, u_const, time_step, taylor_terms);
//
// Inputs:
//           sys - the affine system
//           R_delta - the set relative to x*
//           U - the input set
//           u_const - the constant input (n)
//           time_step - the step size
//           taylor_terms - the order of the series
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
// Last update:   16-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/linReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The exponential a test set (none: Tensor::expm).
std::function<Tensor(const Tensor &)> g_expm;

/// The powers of A, with the exponential a test set.
TaylorLinSys aux_taylor(const Tensor &A) {
    TaylorLinSys taylor(A);
    if (g_expm) {
        taylor.set_expm([A, expm = g_expm](double dt) { return expm(A * dt); });
    }
    return taylor;
}
} // namespace


// ===========================================  MAIN  =========================================== //

AffineStep priv_affine_step(const LinearSys &sys, const Zonotope &R_delta, const Zonotope &U,
                            const Tensor &u_const, double time_step, int taylor_terms) {
    // 1. the number of states
    const int64_t n = R_delta.center().expand_dims(-1).shape()[0];
    // 2. the powers of A are shared by every solution of the step; one block
    TaylorLinSys taylor = aux_taylor(sys.A());
    Blocks blocks = priv_one_block(n);
    // 3. the constant input as a point set
    const Zonotope u = Zonotope(u_const, u_const.zeros_like({0, n}));
    // 4. the block step
    BlockStep step = priv_one_step(sys, taylor, blocks, R_delta, U, u, time_step, taylor_terms);
    // 5. the sets of the step with the data of the powers and the blocks
    return {std::move(taylor), std::move(blocks), std::move(step.time_interval[0]),
            std::move(step.time_point[0])};
}

/// The input set without its center: none without inputs, the zero set without a set.
std::optional<Zonotope> priv_centered_inputs(const Tensor &like, int64_t m,
                                             const std::optional<Zonotope> &U) {
    // 1. no inputs: none
    if (m == 0) {
        return std::nullopt;
    }
    // 2. the input set without its center, the zero set without a set
    return U ? *U - U->center() : Zonotope(like.zeros_like({m}), like.zeros_like({0, m}));
}

void priv_check_exploded(const Tensor &error) {
    // 1. an error that exploded fails
    if (priv_exploded(error)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the linearization error exploded; the reachable set grows without "
                  "bound (the time_step may be too large)");
    }
}

void priv_affine_step_set_expm(std::function<Tensor(const Tensor &)> expm) {
    // 1. the exponential of the steps from now on
    g_expm = std::move(expm);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

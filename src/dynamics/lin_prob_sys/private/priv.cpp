// priv - one step of the laws of a linear system driven by white noise
//
// At the end of a step of size h the laws are N(mu, F S F' + N(h)): mu in the reachable set of the
// means, S the covariance at the start, F = e^(A h) and N(h) the noise of the step. Within the
// step, at the time s, the covariance is F(s) S F(s)' + N(s). A point z of the confidence set of
// N(0, S), the ellipsoid of the radius gamma, moves by y(s) = (F(s) - I) z, the solution of y' =
// A y + A z from 0, so that the reachable set D of that system for the inputs A z, z in the box of
// the ellipsoid, holds all these moves. By the triangle inequality of the covariances the
// confidence set of the law at every s lies in that of N(mu, S + N(h)) with mu moved by D. The
// covariances of the result are matrices above the exact ones, so that rounding does not shrink a
// confidence set.
//
// Syntax:
//           ProbStep S = priv_prob_step(sys, R, U, alg);
//           priv_check_step(sys, R, U, alg);
//
// Inputs:
//           sys - a linear system driven by white noise
//           R - the laws at the start of the step
//           U - the input set, or none for the input 0
//           alg - the options
//
// Outputs:
//           S - the laws over the step and at its end
//
// Guarantee: outer
//
// See also: noise_covariance, LinearSys::reach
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
// CORA: contDynamics/@linProbSys/private/priv_pexpm.m
// CORA: contDynamics/@linProbSys/private/priv_tie.m
// CORALean: ContDynamics/LinProbSys/Operations/ProbStepFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/lin_prob_sys/private/priv.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_prob_sys/algorithms/prob_standard.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One step of a linear system from X for the inputs U.
ReachSet<> aux_step(const LinearSys &sys, const Zonotope &X, const std::optional<Zonotope> &U,
                    const alg::ProbStandard &alg) {
    // a system with inputs and no input set has the input 0
    std::optional<Zonotope> V = U;
    if (sys.input_dim() > 0 && !V) {
        const Tensor &c = X.center();
        V = Zonotope(c.zeros_like({sys.input_dim()}), c.zeros_like({0, sys.input_dim()}));
    }
    return sys.reach({.initial_set = X, .input_set = V, .t_final = alg.time_step},
                     alg::Standard{.time_step = alg.time_step,
                                   .taylor_terms = alg.taylor_terms,
                                   .zonotope_order = alg.zonotope_order});
}

/// The moves (e^(A s) - I) z of the points z of the confidence set around the means, for all times
/// s of the step.
Zonotope aux_moves(const LinProbSys &sys, const ProbZonotope &R, const alg::ProbStandard &alg) {
    const Tensor &c = R.center();
    const int64_t n = c.size(0);
    const Zonotope origin(c.zeros_like(), c.zeros_like({0, n}));
    // the half-widths gamma sqrt(S_ii) of the box of the ellipsoid
    const Tensor variances =
        R.sigma().diagonal().squeeze(-1).scalar_op(Tensor::Binary::maximum, 0.0);
    const Tensor widths = (Interval(variances, variances).sqrt() * R.gamma()).sup();
    // y' = A y + A z from 0 with z in the box
    const LinearSys system(sys.A(), sys.A());
    return aux_step(system, origin, Zonotope(c.zeros_like(), widths.expand_dims(-1).diag()), alg)
        .time_interval.front();
}

} // namespace


// ===========================================  MAIN  =========================================== //

ProbStep priv_prob_step(const LinProbSys &sys, const ProbZonotope &R,
                        const std::optional<Zonotope> &U, const alg::ProbStandard &alg) {
    // 1. the reachable means over the step and at its end
    const ReachSet<> means = aux_step(sys.linear_sys(), R.mean(), U, alg);
    // 2. the noise of the step and the flow
    const Noise noise = priv_noise(sys.A(), sys.C(), alg.time_step);
    // 3. the laws over the step: the means enlarged by the moves of the confidence set
    const Zonotope over = means.time_interval.front() + aux_moves(sys, R, alg);
    const Interval start = Interval::matrix(R.sigma(), R.sigma());
    const Tensor sigma = priv_covariance_above(start.plus(noise.covariance));
    // 4. the covariance at the end
    const Interval moved = noise.flow.matmul(R.sigma()).matmul(noise.flow.transpose());
    const Tensor last = priv_covariance_above(moved.plus(noise.covariance));
    // 5. the step
    return {ProbZonotope::from_covariance(over.reduce(alg.zonotope_order), sigma, R.gamma()),
            ProbZonotope::from_covariance(means.time_point.back(), last, R.gamma())};
}

void priv_check_step(const LinProbSys &sys, const ProbZonotope &R, const std::optional<Zonotope> &U,
                     const alg::ProbStandard &alg) {
    // 1. the options
    validate_options(alg);
    // 2. the dimensions of the sets
    if (!(R.dim() == sys.dim() && (!U || U->dim() == sys.input_dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the sets must be of the " +
                                                 std::to_string(sys.dim()) + " states and the " +
                                                 std::to_string(sys.input_dim()) + " inputs");
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

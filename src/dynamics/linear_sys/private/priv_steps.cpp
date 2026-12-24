// priv_steps - the building blocks of one step of reach on a partitioned state
//
// See also: priv_steps.h
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.
//    [2] A. Girard, C. Le Guernic, O. Maler. "Efficient computation of reachable sets of linear
//        time-invariant systems with inputs", HSCC 2006, LNCS 3927, pp. 257-271.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_curvatureInput.m
// CORA: contDynamics/@linearSys/private/priv_curvatureState.m
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m
// CORA: contDynamics/@linearSys/private/priv_reach_wrappingfree.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_steps.h"
#include "cora/dynamics/dynamics/algorithms/name_of.h"
#include "cora/dynamics/linear_sys/algorithms/linear_reach.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <optional>
#include <string>
#include <utility>
#include <variant>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the point c is 0.
bool aux_is_zero(const Tensor &c) {
    return Zonotope(c, c.zeros_like({0, c.size(-1)})).representsa("origin", 0.0);
}

/// conv(0, Ptp) for every block.
BlockSets aux_hull_with_origin(const BlockSets &Ptp) {
    BlockSets out;
    for (const Zonotope &P : Ptp) {
        out.push_back(P.convex_hull(P.center().zeros_like()));
    }
    return out;
}

/// The integral of e^{A t} over the step applied to the blocks: A^-1 (e^{A dt} - I) where that is
/// accurate (closed_integral), else the series of A^eta dt^(eta+1)/(eta+1)! plus the remainder.
BlockSets aux_integral(const LinearSys &sys, TaylorLinSys &taylor, const Blocks &blocks,
                       const BlockSets &Ub, double time_step, int taylor_terms) {
    if (const std::optional<Tensor> M = taylor.closed_integral(time_step)) {
        return priv_block_mtimes(*M, blocks, Ub);
    }
    const Tensor Asum = priv_series(sys, taylor, time_step, taylor_terms);
    const Interval E = priv_remainder(sys, time_step, taylor_terms);
    return priv_block_plus(priv_block_mtimes(Asum, blocks, Ub), priv_block_mtimes(E, blocks, Ub));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Inputs ------------------------------------------------------------------------------------------

CenteredInput priv_center_input(const std::optional<Zonotope> &U, const std::optional<Tensor> &u) {
    // 1. whether there is a center to move: an input set whose center is not 0
    const bool off_origin = U && !aux_is_zero(U->center());
    // 2. without one nothing changes
    if (!off_origin) {
        return {U, u};
    }
    // 3. the set around 0, its center added to the constant input
    const Tensor c = U->center();
    return {Zonotope(c.zeros_like(), U->generators()), u ? *u + c : c};
}


// Options -----------------------------------------------------------------------------------------

StepAlgorithm priv_step_algorithm(const alg::LinearReach &alg) {
    // 1. the algorithm standard: its own options; single operations are CORA's, without a proof
    if (const auto *a = std::get_if<alg::Standard>(&alg)) {
        return {a->time_step, a->taylor_terms, a->zonotope_order, false};
    }
    // 2. the algorithm wrapping_free: the zonotope order of standard
    if (const auto *a = std::get_if<alg::WrappingFree>(&alg)) {
        return {a->time_step, a->taylor_terms, alg::Standard{}.zonotope_order, true};
    }
    // 3. any other algorithm is refused
    CORA_FAIL(Error::not_supported, std::string("it serves the algorithms standard and "
                                                "wrapping_free, not ") +
                                        alg::name_of(alg));
}

ReachStep priv_finite_step(ReachStep step) {
    // 1. the set over the step
    priv_check_finite(step.time_interval);
    // 2. the set at its end
    priv_check_finite(step.time_point);
    // 3. the step
    return step;
}

Interval priv_remainder(const LinearSys &sys, double time_step, int taylor_terms) {
    // 1. the remainder of the exponential series, scaled by the step
    return time_step * sys.expm_remainder(time_step, taylor_terms);
}

Tensor priv_series(const LinearSys &sys, TaylorLinSys &taylor, double time_step, int taylor_terms) {
    // 1. the first term dt I
    Tensor sum = sys.A().eye_like() * time_step;
    // 2. the terms A^eta dt^(eta+1)/(eta+1)! up to the Taylor order
    for (int eta = 1; eta <= taylor_terms; ++eta) {
        sum = sum + taylor.Apower(eta) * taylor.dtoverfac(time_step, eta + 1);
    }
    // 3. the series
    return sum;
}


// Homogeneous solution ----------------------------------------------------------------------------

BlockHomogeneous priv_homogeneous(const LinearSys &sys, TaylorLinSys &taylor, const Blocks &blocks,
                                  const BlockSets &Xb, double time_step, int taylor_terms) {
    // 1. the correction matrix of the state
    const Interval F = sys.correction_matrix_state(time_step, taylor_terms);
    // 2. the time-point solution e^{A dt} X and the curvature F X
    return {priv_block_mtimes(taylor.e_adt(time_step), blocks, Xb),
            priv_block_mtimes(F, blocks, Xb)};
}

BlockSets priv_homogeneous_interval(const BlockSets &Xb, const BlockSets &Htp,
                                    const BlockSets &state_curvature) {
    // 1. the enclosure of the start and the end of the step, plus the curvature
    return priv_block_plus(priv_block_enclose(Xb, Htp), state_curvature);
}


// Input solutions ---------------------------------------------------------------------------------

// the terms of the series stay apart, each with its own generators
BlockSets priv_particular_time_varying(const LinearSys &sys, TaylorLinSys &taylor,
                                       const Blocks &blocks, const Zonotope &U, double time_step,
                                       int taylor_terms) {
    // 1. an input set of the origin adds nothing (a batch has no single answer to representsa)
    if (U.center().ndim() == 1 && U.representsa("origin", 0.0)) {
        return priv_block_origin(U.center(), blocks);
    }
    // 2. the input set by blocks
    const BlockSets Ub = priv_decompose(U, blocks);
    // 3. dt I U: a batch of systems batches the first term as well, like all the others
    BlockSets P = priv_block_mtimes(sys.A().eye_like() * time_step, blocks, Ub);
    // 4. every term A^eta dt^(eta+1)/(eta+1)! is kept as generators of its own
    for (int eta = 1; eta <= taylor_terms; ++eta) {
        const Tensor term = taylor.Apower(eta) * taylor.dtoverfac(time_step, eta + 1);
        P = priv_block_plus(P, priv_block_mtimes(term, blocks, Ub));
    }
    // 5. the remainder of the series
    const Interval E = priv_remainder(sys, time_step, taylor_terms);
    // 6. the terms plus the remainder
    return priv_block_plus(P, priv_block_mtimes(E, blocks, Ub));
}

BlockConstant priv_particular_constant(const LinearSys &sys, TaylorLinSys &taylor,
                                       const Blocks &blocks, const Zonotope &U, double time_step,
                                       int taylor_terms) {
    // 1. an input set of the origin adds nothing
    if (U.center().ndim() == 1 && U.representsa("origin", 0.0)) {
        const BlockSets zero = priv_block_origin(U.center(), blocks);
        return {zero, zero, zero};
    }
    // 2. the input set by blocks
    const BlockSets Ub = priv_decompose(U, blocks);
    // 3. the solution at the end of the step: in closed form where that is accurate
    BlockSets Ptp = aux_integral(sys, taylor, blocks, Ub, time_step, taylor_terms);
    // 4. the correction matrix of the input
    const Interval G = sys.correction_matrix_input(time_step, taylor_terms);
    // 5. the curvature of the input
    BlockSets C_input = priv_block_mtimes(G, blocks, Ub);
    // 6. the solution over the step: the hull with the origin, plus the curvature
    BlockSets Pti = priv_block_plus(aux_hull_with_origin(Ptp), C_input);
    // 7. the solutions and the curvature
    return {std::move(Ptp), std::move(C_input), std::move(Pti)};
}


// One step ----------------------------------------------------------------------------------------

// the solutions of the input and of the state, then the sets of the step
BlockStep priv_one_step(const LinearSys &sys, TaylorLinSys &taylor, const Blocks &blocks,
                        const Zonotope &X, const Zonotope &U, const Zonotope &u, double time_step,
                        int taylor_terms) {
    // 1. the time-varying input solution
    const BlockSets PU =
        priv_particular_time_varying(sys, taylor, blocks, U, time_step, taylor_terms);
    // 2. the constant input solution
    BlockConstant Pu = priv_particular_constant(sys, taylor, blocks, u, time_step, taylor_terms);
    // 3. the state by blocks
    const BlockSets Xb = priv_decompose(X, blocks);
    // 4. the homogeneous solution
    BlockHomogeneous H = priv_homogeneous(sys, taylor, blocks, Xb, time_step, taylor_terms);
    // 5. the constant input shifts the end of the step
    const BlockSets Htp = priv_block_plus(H.time_point, Pu.time_point);
    // 6. the step is enclosed
    const BlockSets Hti = priv_homogeneous_interval(Xb, Htp, H.state_curvature);
    // 7. the time-point set: the end of the step plus the time-varying input
    BlockSets Rtp = priv_block_plus(Htp, PU);
    // 8. the set over the step: the enclosure plus the input solution and its curvature
    BlockSets Rti = priv_block_plus(Hti, priv_block_plus(PU, Pu.input_curvature));
    // 9. the sets and their parts
    return {std::move(Rtp),
            std::move(Rti),
            Htp,
            Hti,
            PU,
            std::move(Pu.time_point),
            std::move(H.state_curvature),
            std::move(Pu.input_curvature)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

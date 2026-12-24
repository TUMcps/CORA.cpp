// priv_steps - the building blocks of one step of reach on a partitioned state
//
// The solutions of a step, as CORA's homogeneousSolution, particularSolution_timeVarying,
// particularSolution_constant and oneStep compute them: per block of the state, the public
// operations of LinearSys call them with the one block that spans the state.
//
// Syntax:
//           BlockStep s = priv_one_step(sys, taylor, blocks, X, U, u, time_step, taylor_terms);
//
// Inputs:
//           taylor - the powers of A and e^{A dt}
//           blocks - the partition of the state
//           X - set of the state space
//           U - input set of the state space
//           u - the constant input as a point (n, 1)
//
// Outputs:
//           the sets of one step, one list entry per block
//
// See also: priv_block.h, linear_sys.h
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.
//    [2] A. Girard, C. Le Guernic, O. Maler. "Efficient computation of reachable sets of linear
//        time-invariant systems with inputs", HSCC 2006, LNCS 3927, pp. 257-271.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_curvatureInput.m
// CORA: contDynamics/@linearSys/private/priv_curvatureState.m
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m
// CORA: contDynamics/@linearSys/private/priv_reach_wrappingfree.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/linear_reach.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"

#include <optional>
#include <vector>

namespace cora::dynamics {

/// A list of zonotopes, one per block.
using BlockSets = std::vector<sets::Zonotope>;

struct BlockHomogeneous {
    BlockSets time_point, state_curvature;
};

struct BlockConstant {
    BlockSets time_point, input_curvature, time_interval;
};

struct BlockStep {
    BlockSets time_point, time_interval, homogeneous_time_point, homogeneous_time_interval,
        time_varying, constant, state_curvature, input_curvature;
};

/// The options of a step operation that init_reach and post share, from the algorithm.
struct StepAlgorithm {
    double time_step;
    int taylor_terms, zonotope_order;
    bool wrapping_free;
};

/// An input set and constant input with the center of the set moved into the constant input.
struct CenteredInput {
    std::optional<sets::Zonotope> U;
    std::optional<Tensor> u;
};

/// The input set U - center(U) and the constant input u + center(U); both unchanged where the
/// center of U is 0 or there is no U. A step takes the solution of the set for the whole step,
/// which holds the earlier times only if 0 is in the set.
CenteredInput priv_center_input(const std::optional<sets::Zonotope> &U,
                                const std::optional<Tensor> &u);

/// The step options of "standard" or "wrapping_free"; the others (their steps are not those of
/// init_reach and post) are refused with Error::not_supported, naming the operation.
StepAlgorithm priv_step_algorithm(const alg::LinearReach &alg);

/// The step itself; raises Error::reach_set_explosion if a set of it is not finite, as it encloses
/// nothing then.
ReachStep priv_finite_step(ReachStep step);

/// dt E, the remainder of the series of e^{A dt} that enters the input solutions.
sets::Interval priv_remainder(const LinearSys &sys, double time_step, int taylor_terms);

/// The series sum_{eta=0}^{order} A^eta dt^(eta+1) / (eta+1)! as one matrix.
Tensor priv_series(const LinearSys &sys, TaylorLinSys &taylor, double time_step, int taylor_terms);

/// e^{A dt} X and F X for the blocks Xb of a set.
BlockHomogeneous priv_homogeneous(const LinearSys &sys, TaylorLinSys &taylor, const Blocks &blocks,
                                  const BlockSets &Xb, double time_step, int taylor_terms);

/// The enclosure of the step: enclose(Xb, Htp) + state_curvature.
BlockSets priv_homogeneous_interval(const BlockSets &Xb, const BlockSets &Htp,
                                    const BlockSets &state_curvature);

/// The solution at the end of the step of the input u(t) in U with the terms of A kept apart.
BlockSets priv_particular_time_varying(const LinearSys &sys, TaylorLinSys &taylor,
                                       const Blocks &blocks, const sets::Zonotope &U,
                                       double time_step, int taylor_terms);

/// The solution of the constant input in U (a point for one input) and its curvature.
BlockConstant priv_particular_constant(const LinearSys &sys, TaylorLinSys &taylor,
                                       const Blocks &blocks, const sets::Zonotope &U,
                                       double time_step, int taylor_terms);

/// One step from X with the input set U and the constant input u.
BlockStep priv_one_step(const LinearSys &sys, TaylorLinSys &taylor, const Blocks &blocks,
                        const sets::Zonotope &X, const sets::Zonotope &U, const sets::Zonotope &u,
                        double time_step, int taylor_terms);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

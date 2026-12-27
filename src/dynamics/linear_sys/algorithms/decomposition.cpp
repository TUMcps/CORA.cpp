// decomposition - the steps of the algorithms "decomposition" and "from_start" of LinearSys::reach
//
// The first step is solved once (one_step): the sets Htp_0, Hti_0 of the homogeneous solution and
// the input solutions PU_0, Pu_0. Step k maps them forward by Q = e^{A dt}^(k-1), so the error of
// the sets does not accumulate over the steps:
//    Htp = Q Htp_0,  Hti = Q Hti_0,  PU <- reduce(PU + Q PU_0 + P Pu_0),  P = e^{A dt}^(k-2)
//    time_interval_k = Hti + PU + C_input,  time_point_k = Htp + PU
// With a partition of the state each set is a list of blocks, mapped block by block. FromStart is
// the same with the whole state as one block.
//
// The constant input of the first step is added at every step (C_input), and PU accumulates
// whenever there is an input set (docs/cora-differences.md).
//
// Syntax:
//           alg::Steps<> steps = alg.start(sys, problem);
//           std::optional<alg::Step<>> step = steps.next();
//
// Inputs:
//           sys - the system
//           problem - initial_set, input_set (none: no input) and t_final
//
// Outputs:
//           step - the set at the end of the step and the set over it
//
// See also: decomposition.h, from_start.h, steps.h, one_step, LinearSys::reach
//
// References:
//    [1] S. Bogomolov, M. Forets, G. Frehse, A. Podelski, C. Schilling. "Decomposing reach set
//        computations with low-dimensional sets and high-dimensional matrices", Information and
//        Computation 289, 2022.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_fromStart.m
// CORA: contDynamics/@linearSys/private/priv_reach_decomp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/decomposition.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/from_start.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "global/horizon_step.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The input solution ------------------------------------------------------------------------------

/// The blocks of PU reduced to `order`, as one set so that the blocks keep their coupling.
BlockSets aux_reduce(const BlockSets &PU, const Blocks &blocks, int order) {
    if (PU.size() == 1) {
        return {PU[0].reduce(order)};
    }
    return priv_decompose(priv_recompose(PU).reduce(order), blocks);
}

/// Raises if the partition does not cover the state of the system.
void aux_check_partition(const Decomposition &options, const LinearSys &sys) {
    if (!(options.partition.back()[1] == sys.dim() - 1)) {
        CORA_FAIL(Error::wrong_value, "the partition must end at the last state " +
                                          std::to_string(sys.dim() - 1) + ", got " +
                                          std::to_string(options.partition.back()[1]));
    }
}


// The steps ---------------------------------------------------------------------------------------

/// The steps of the algorithm: the first step solved once, and the matrices that map it forward.
class DecompositionSteps {
  public:
    DecompositionSteps(const LinearSys &sys, const ReachProblem<> &problem,
                       const Decomposition &options)
        : sys_(&sys), options_(options), taylor_(sys.A()),
          X_(problem.initial_set->linear_map(sys.A().eye_like())), // broadcasts a batch of sets
          steps_(priv_num_steps(problem.t_final, options.time_step)), has_input_(problem.input_set),
          U_(origin(problem)), u_(U_) {
        // the constant input comes from the center of the input set, as in canonical_form
        if (has_input_) {
            const CanonicalForm cf = sys.canonical_form(*problem.input_set);
            U_ = cf.U;
            u_ = Zonotope(cf.u.squeeze(-1), cf.u.zeros_like({0, sys.dim()}));
        }
    }

    /// The initial set, broadcast to the batch of systems.
    Zonotope initial() const { return X_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The next step, none after the last; raises if a set of it is not finite.
    std::optional<Step<>> next() {
        // 1. the horizon is reached: no step
        if (k_ >= steps_) {
            return std::nullopt;
        }
        // 2. the first step is solved, a later one maps it forward
        Step<> step = k_ == 0 ? first() : later();
        // 3. sets with NaN or infinity enclose nothing
        priv_check_finite(step.time_point);
        priv_check_finite(*step.time_interval);
        // 4. the next call gives the following step
        ++k_;
        return step;
    }

  private:
    /// The set of the origin, in the shape of the initial set.
    static Zonotope origin(const ReachProblem<> &problem) {
        const Tensor &c = problem.initial_set->center();
        return Zonotope(c.zeros_like(), c.zeros_like({0, problem.initial_set->dim()}));
    }

    /// The first step: all sets of it are kept to map forward.
    Step<> first() {
        first_ = priv_one_step(*sys_, taylor_, options_.partition, X_, U_, u_, options_.time_step,
                               options_.taylor_terms);
        e_adt_ = taylor_.e_adt(options_.time_step);
        P_ = sys_->A().eye_like();
        Q_ = e_adt_;
        PU_ = first_->time_varying;
        return {priv_recompose(first_->time_point), priv_recompose(first_->time_interval),
                options_.time_step};
    }

    /// A later step: the first one mapped by Q = e^{A dt}^(k-1), the input solution accumulated.
    Step<> later() {
        const Blocks &blocks = options_.partition;
        // with inputs, the first step's curvature of the constant input is mapped with it
        BlockSets Hti = priv_block_mtimes(
            Q_, blocks,
            has_input_ ? priv_block_plus(first_->homogeneous_time_interval, first_->input_curvature)
                       : first_->homogeneous_time_interval);
        BlockSets Htp = priv_block_mtimes(Q_, blocks, first_->homogeneous_time_point);
        if (has_input_) {
            // the time-varying part of the new step and the constant input of the one before
            PU_ = priv_block_plus(PU_, priv_block_mtimes(Q_, blocks, first_->time_varying));
            PU_ = priv_block_plus(PU_, priv_block_mtimes(P_, blocks, first_->constant));
            PU_ = aux_reduce(PU_, blocks, options_.zonotope_order);
            Hti = priv_block_plus(Hti, PU_);
            Htp = priv_block_plus(Htp, PU_);
        }
        P_ = Q_;
        Q_ = Q_.matmul(e_adt_);
        return {priv_recompose(Htp), priv_recompose(Hti), options_.time_step};
    }

    const LinearSys *sys_;
    Decomposition options_;
    TaylorLinSys taylor_;
    Zonotope X_;
    int steps_;
    bool has_input_;
    Zonotope U_, u_;
    int k_ = 0;
    std::optional<BlockStep> first_;
    Tensor e_adt_, P_, Q_;
    BlockSets PU_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

void Decomposition::check(const LinearSys &sys, const ReachProblem<> &) const {
    // 1. the partition covers the state
    aux_check_partition(*this, sys);
}

Steps<> Decomposition::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the terms c and E are inputs here
    priv_require_canonical(sys);
    // 2. the first step is solved at the first call of next
    return Steps<>(DecompositionSteps(sys, problem, on_horizon(*this, problem.t_final)));
}

Steps<> FromStart::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the same as the decomposition with the whole state as one block
    return Decomposition{time_step, taylor_terms, zonotope_order, priv_one_block(sys.dim())}.start(
        sys, problem);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

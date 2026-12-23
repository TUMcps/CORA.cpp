// priv_wrapping_free_steps - the steps of the algorithm "wrapping_free" of LinearSys::reach
//
// Moved out of algorithms/wrapping_free.cpp so that the steps can be built from the matrices of the
// step and the input solution (a test supplies e^{A dt}, F and the input solution), as the system
// builds them.
//
// Syntax:
//           WrappingFreeSteps<Zonotope> steps(options, matrices, X0);
//           std::optional<Step<Zonotope>> step = steps.next();
//
// Inputs:
//           options - the options of the algorithm
//           matrices - e^{A dt}, correction matrix, number of steps and input solution
//           X0 - initial set
//
// Outputs:
//           step - the set at the end of the step and the set over it
//
// See also: algorithms/wrapping_free.cpp, steps.h
//
// References:
//    [1] A. Girard, C. Le Guernic, O. Maler. "Efficient computation of reachable sets of linear
//        time-invariant systems with inputs", HSCC 2006, LNCS 3927, pp. 257-271.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_wrappingfree.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv_step_matrices.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <optional>
#include <utility>

namespace cora::dynamics::alg {

/// The steps of the algorithm on sets of the class S: e^{A dt}, the first step's enclosure and
/// the sets that the next step starts from.
template <class S>
    requires WrappingFreeOperations::all<S>
class WrappingFreeSteps {
  public:
    /// The steps from the matrices of the step and the initial set, broadcast to the batch of
    /// systems.
    WrappingFreeSteps(const WrappingFree &options, StepMatrices m, const S &initial_set)
        : options_(options), e_adt_(std::move(m.e_adt)), F_(std::move(m.F)), steps_(m.steps),
          in_(std::move(m.in)),
          // the identity map broadcasts the initial set to a batch of systems
          X0_(initial_set), X_(X0_.linear_map(e_adt_.eye_like())), R0_(X_), Htp_(X_), Hti_(X_),
          e_akdt_(e_adt_.eye_like()) {
        if (in_) {
            PUnext_ = in_->PU;
            PUrad_ = in_->PU.interval().half_width(); // the time-varying solution, a box around 0
        } else {
            R0_ = priv_enclose(X0_, X0_.linear_map(e_adt_)).plus(X0_.linear_map(F_));
        }
    }

    /// The steps of the system: e^{A dt}, the curvature matrix and the input solution of one step.
    WrappingFreeSteps(const LinearSys &sys, const ReachProblem<S> &problem,
                      const WrappingFree &options)
        : WrappingFreeSteps(options, priv_step_matrices(sys, problem, options),
                            *problem.initial_set) {}

    /// The initial set, broadcast to the batch of systems.
    S initial() const { return X_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The next step, none after the last; raises if a set of it is not finite.
    std::optional<Step<S>> next() {
        // 1. the horizon is reached: no step
        if (k_ >= steps_) {
            return std::nullopt;
        }
        // 2. the step, with the input solution if there is an input set
        Step<S> step = in_ ? with_input() : without_input();
        // 3. sets with NaN or infinity enclose nothing
        sets::priv_check_finite(step.time_point);
        sets::priv_check_finite(*step.time_interval);
        // 4. the next call gives the following step
        ++k_;
        return step;
    }

  private:
    /// The step without input: the enclosure of the first step mapped by e^{A k dt}.
    Step<S> without_input() {
        S interval = R0_.linear_map(e_akdt_);
        e_akdt_ = e_akdt_.matmul(e_adt_);
        return {X0_.linear_map(e_akdt_), std::move(interval), options_.time_step};
    }

    /// The step with input: the affine solutions, and the input solution as a box.
    Step<S> with_input() {
        if (k_ == 0) {
            Htp_ = X_.linear_map(e_adt_) + in_->Pu;
            // the curvature of the constant input belongs to the set that the later steps map
            Hti_ = priv_enclose(X_, Htp_).plus(X_.linear_map(F_)).plus(in_->Cinput);
            return {Htp_.plus(in_->PU), Hti_.plus(in_->PU), options_.time_step};
        }
        Hti_ = Hti_.linear_map(e_adt_) + in_->Pu;
        Htp_ = Htp_.linear_map(e_adt_) + in_->Pu;
        PUnext_ = PUnext_->linear_map(e_adt_);
        PUrad_ = PUrad_ + PUnext_->interval().half_width();
        const sets::Zonotope PU = priv_box(PUrad_.expand_dims(-1));
        return {Htp_.plus(PU), Hti_.plus(PU), options_.time_step};
    }

    WrappingFree options_;
    Tensor e_adt_;
    sets::Interval F_;
    int steps_;
    std::optional<InputSolution> in_;
    int k_ = 0;
    S X0_, X_, R0_, Htp_, Hti_;
    std::optional<sets::Zonotope> PUnext_; // the input solution of the step (with input)
    Tensor e_akdt_, PUrad_;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

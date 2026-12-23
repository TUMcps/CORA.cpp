// priv_standard_stepper - the steps of the algorithm "standard" of LinearSys::reach
//
// Moved out of algorithms/standard.cpp so that the steps can be built from the matrices of the step
// and the input solution (a test supplies e^{A dt}, F and the input solution), as the system builds
// them.
//
// Syntax:
//           StandardStepper<Zonotope> steps(options, matrices, X0);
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
// See also: algorithms/standard.cpp, steps.h
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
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

/// The steps of the algorithm on sets of the class S: e^{A dt}, the curvature matrix, the input
/// solution of one step, and the sets that the next step starts from.
template <class S>
    requires StandardOperations::all<S>
class StandardStepper {
  public:
    /// The steps from the matrices of the step and the initial set, broadcast to the batch of
    /// systems.
    StandardStepper(const Standard &options, StepMatrices m, const S &initial_set)
        : options_(options), e_adt_(std::move(m.e_adt)), F_(std::move(m.F)), steps_(m.steps),
          in_(std::move(m.in)),
          // the identity map broadcasts the initial set to a batch of systems
          X_(initial_set.linear_map(e_adt_.eye_like())), Htp_(X_), Hti_(X_) {
        if (in_) {
            PUnext_ = in_->PU;
            PU_ = in_->PU;
        }
    }

    /// The steps of the system: e^{A dt}, the curvature matrix and the input solution of one step.
    StandardStepper(const LinearSys &sys, const ReachProblem<S> &problem, const Standard &options)
        : StandardStepper(options, priv_step_matrices(sys, problem, options),
                          *problem.initial_set) {}

    /// The initial set, broadcast to the batch of systems.
    S initial() const { return X_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The number of steps.
    int step_count() const { return steps_; }

    /// The next step, none after the last; raises if a set of it is not finite.
    std::optional<Step<S>> next() {
        // 1. the horizon is reached: no step
        if (k_ >= steps_) {
            return std::nullopt;
        }
        // 2. the step, with the input solution if there is an input set, and then the next one
        const int k = k_++;
        std::optional<Step<S>> step = in_ ? with_input(k) : without_input();
        // 3. sets with NaN or infinity enclose nothing
        sets::priv_check_finite(step->time_point);
        sets::priv_check_finite(*step->time_interval);
        return step;
    }

  private:
    /// The step without input: propagate the set, enclose both, and enlarge by the curvature.
    std::optional<Step<S>> without_input() {
        S Xnext = X_.linear_map(e_adt_);
        const S H = priv_enclose(X_, Xnext);
        const S C = X_.linear_map(F_);
        X_ = Xnext;
        // the step is built in the optional: a step is not moved from one to the other
        return std::optional<Step<S>>(std::in_place, std::move(Xnext), H.plus(C),
                                      options_.time_step);
    }

    /// The step with input: the affine solutions of the time point and of the interval, mapped on
    /// from the first step, and the time-varying input solution of one more step.
    std::optional<Step<S>> with_input(int k) {
        if (k == 0) {
            Htp_ = X_.linear_map(e_adt_) + in_->Pu;
            // the curvature of the constant input belongs to the set that the later steps map
            Hti_ = priv_enclose(X_, Htp_).plus(X_.linear_map(F_)).plus(in_->Cinput);
        } else {
            Htp_ = (Htp_.linear_map(e_adt_) + in_->Pu).reduce(options_.zonotope_order);
            Hti_ = (Hti_.linear_map(e_adt_) + in_->Pu).reduce(options_.zonotope_order);
            PUnext_ = PUnext_->linear_map(e_adt_);
            PU_ = PU_->plus(*PUnext_).reduce(options_.zonotope_order);
        }
        return std::optional<Step<S>>(std::in_place, Htp_.plus(*PU_), Hti_.plus(*PU_),
                                      options_.time_step);
    }

    Standard options_;
    Tensor e_adt_;
    sets::Interval F_;
    int steps_;
    std::optional<InputSolution> in_;
    int k_ = 0;
    // the time-point set (without input), or the affine solutions (with)
    S X_, Htp_, Hti_;
    // the input solution of the step and its sum (with input)
    std::optional<sets::Zonotope> PUnext_, PU_;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// priv_poly_steps - the steps of a fixed step size on polynomial zonotopes
//
// Not for callers of the class: the algorithms Linearization and Polynomialization use it. Each
// step is computed from the one before by a function of the algorithm; the first starts from the
// initial set with the error 0 and is not reduced, the later ones are reduced by a function of the
// algorithm as well.
//
// Syntax:
//           alg::Steps<sets::PolyZonotope> steps(PolyFixedSteps(sys, problem, options, step,
//           reduce));
//
// Inputs:
//           step - the function of the algorithm that computes a step from the set and the error
//           reduce - the function of the algorithm that reduces both sets of a step
//
// See also: linearization.cpp, polynomialization.cpp, steps.h

// Authors:       Claude Sonnet 5.5
// Written:       09-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/nonlinearSys/poly_steps

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <optional>
#include <utility>

namespace cora::dynamics {

/// The steps of a fixed step size: Options has time_step, Step computes a PolyNonlinearStep from
/// the set, the error and the input set, and Reduce reduces both sets of one.
template <class Options, class Step, class Reduce>
class PolyFixedSteps {
  public:
    PolyFixedSteps(const NonlinearSys &sys, const ReachProblem<sets::PolyZonotope> &problem,
                   const Options &options, Step step, Reduce reduce)
        : sys_(&sys), options_(options), X0_(*problem.initial_set), U_(problem.input_set),
          steps_(priv_num_steps(problem.t_final, options.time_step)), step_(std::move(step)),
          reduce_(std::move(reduce)) {}

    /// The initial set.
    sets::PolyZonotope initial() const { return X0_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The next step, none after the last.
    std::optional<alg::Step<sets::PolyZonotope>> next() {
        // 1. the horizon is reached: no step
        if (k_ >= steps_) {
            return std::nullopt;
        }
        // 2. the first step from the initial set (error 0), a later one from the step before
        last_ = priv_finite_step(
            k_++ == 0 ? step_(*sys_, X0_, X0_.center().expand_dims(-1).zeros_like(), U_)
                      : reduce_(step_(*sys_, last_->time_point, last_->error, U_)));
        // 3. the step, which is finite
        return alg::Step<sets::PolyZonotope>{last_->time_point, last_->time_interval,
                                             options_.time_step};
    }

  private:
    const NonlinearSys *sys_;
    Options options_;
    sets::PolyZonotope X0_;
    std::optional<sets::Zonotope> U_;
    int steps_;
    int k_ = 0;
    Step step_;
    Reduce reduce_;
    std::optional<PolyNonlinearStep> last_;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

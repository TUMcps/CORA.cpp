// linearization - the steps of the algorithm "linearization" of NonlinearSys::reach
//
// Each step linearizes the dynamics at the center of the set (moved half a step along the flow),
// bounds the linearization error by the Lagrange remainder over the reachable set of the step, and
// starts the next step from the set at its end, reduced to zonotope_order. The first step starts
// from the initial set with the error 0 and is not reduced. On polynomial zonotopes the same steps
// keep the dependency through the linear part.
//
// Syntax:
//           alg::Steps<> steps = alg.start(sys, problem);
//           alg::Steps<sets::PolyZonotope> steps = alg.start(sys, problem_poly);
//
// Inputs:
//           sys - the system
//           problem - initial_set (a zonotope, or a polynomial zonotope), input_set and t_final
//
// Outputs:
//           step - the set at the end of the step and the set over it
//
// See also: linearization.h, steps.h, NonlinearSys::reach
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m
// CORA: contDynamics/@nonlinearSys/initReach.m
// CORA: contDynamics/@nonlinearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_poly_steps.h"

#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps ---------------------------------------------------------------------------------------

/// The steps on zonotopes: the step before, from which the next one starts.
class LinearizationStepper {
  public:
    LinearizationStepper(const NonlinearSys &sys, const ReachProblem<> &problem,
                         const Linearization &options)
        : sys_(&sys), options_(options), X0_(*problem.initial_set), U_(problem.input_set),
          steps_(priv_num_steps(problem.t_final, options.time_step)) {}

    /// The initial set.
    Zonotope initial() const { return X0_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The next step, none after the last.
    std::optional<Step<>> next() {
        // 1. the horizon is reached: no step
        if (k_ >= steps_) {
            return std::nullopt;
        }
        // 2. the first step from the initial set (error 0), a later one from the step before
        if (k_++ == 0) {
            step_ =
                priv_lin_reach(*sys_, X0_, X0_.center().expand_dims(-1).zeros_like(), U_, options_);
        } else {
            step_ = priv_lin_reach(*sys_, step_->time_point, step_->error, U_, options_);
            step_->time_point = step_->time_point.reduce(options_.zonotope_order);
            step_->time_interval = step_->time_interval.reduce(options_.zonotope_order);
        }
        // 3. the step, which must be finite
        step_ = priv_finite_step(std::move(*step_));
        return Step<>{step_->time_point, step_->time_interval, options_.time_step};
    }

  private:
    const NonlinearSys *sys_;
    Linearization options_;
    Zonotope X0_;
    std::optional<Zonotope> U_;
    int steps_;
    int k_ = 0;
    std::optional<NonlinearStep> step_;
};


// The reduction -----------------------------------------------------------------------------------

/// Both sets of a polynomial step reduced: with the reduction that keeps zero independent
/// generators where that applies, else to zonotope_order.
PolyNonlinearStep aux_reduce_poly(const PolyNonlinearStep &next, const Linearization &options) {
    if (options.linear_step != LinearStep::cora && options.tensor_order == 2 &&
        options.error_bound == ErrorBound::loop) {
        return {priv_poly_reduce_cora(next.time_interval, options.zonotope_order),
                priv_poly_reduce_cora(next.time_point, options.zonotope_order), next.error};
    }
    return {next.time_interval.reduce(options.zonotope_order),
            next.time_point.reduce(options.zonotope_order), next.error};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> Linearization::start(const NonlinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the first step is computed at the first call of next
    return Steps<>(LinearizationStepper(sys, problem, *this));
}

Steps<PolyZonotope> Linearization::start(const NonlinearSys &sys,
                                         const ReachProblem<PolyZonotope> &problem) const {
    // 1. the steps of a fixed size on polynomial zonotopes
    const auto step = [this](const NonlinearSys &s, const PolyZonotope &X, const Tensor &error,
                             const std::optional<Zonotope> &U) {
        return priv_lin_reach_poly(s, X, error, U, *this);
    };
    const auto reduce = [this](const PolyNonlinearStep &next) {
        return aux_reduce_poly(next, *this);
    };
    // 2. the first step is computed at the first call of next
    return Steps<PolyZonotope>(PolyFixedSteps(sys, problem, *this, step, reduce));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

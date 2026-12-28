// param_linearization - the steps of reach by the linearization over all parameters
//
// The first step starts from the initial set (init_reach), every other one from the set at the end
// of the last (post), with the parameters of its number if there is one set per step.
//
// Syntax:
//           Steps<> S = alg.start(sys, problem);
//
// Inputs:
//           alg - the options
//           sys - a nonlinear system with uncertain parameters
//           problem - the reach problem
//
// Outputs:
//           S - the steps
//
// See also: NonlinParamSys::init_reach, NonlinParamSys::post

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's reach has the loop of the steps

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/nonlin_param_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "global/horizon_step.h"

#include <cstdint>
#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The steps: the step before, from which the next one starts.
class ParamSteps {
  public:
    ParamSteps(const NonlinParamSys &sys, const ReachProblem<> &problem,
               const ParamLinearization &options)
        : sys_(&sys), options_(options), X0_(*problem.initial_set), U_(problem.input_set),
          P_(*problem.parameter_set), steps_(priv_num_steps(problem.t_final, options.time_step)) {}

    /// The initial set.
    Zonotope initial() const { return X0_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The number of steps.
    int step_count() const { return steps_; }

    /// The next step, none after the last.
    std::optional<Step<>> next() {
        if (k_ >= steps_) {
            return std::nullopt;
        }
        const Interval P = priv_parameters_of_step(P_, k_);
        step_ = k_++ == 0 ? sys_->init_reach(X0_, U_, P, options_)
                          : sys_->post(*step_, U_, P, options_);
        step_ = priv_finite_step(std::move(*step_));
        return Step<>{step_->time_point, step_->time_interval, options_.time_step};
    }

  private:
    const NonlinParamSys *sys_;
    ParamLinearization options_;
    Zonotope X0_;
    std::optional<Zonotope> U_;
    Interval P_;
    int steps_;
    int64_t k_ = 0;
    std::optional<ParamStep> step_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> ParamLinearization::start(const NonlinParamSys &sys, const ReachProblem<> &problem) const {
    // 1. the steps, whose size reaches the horizon
    return Steps<>(ParamSteps(sys, problem, on_horizon(*this, problem.t_final)));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

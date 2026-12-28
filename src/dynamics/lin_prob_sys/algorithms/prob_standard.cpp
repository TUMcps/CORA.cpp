// prob_standard - the steps of reach of a linear system driven by white noise
//
// The first step starts from the initial laws, every other one from those at the end of the last.
//
// Syntax:
//           Steps<ProbZonotope> S = alg.start(sys, problem);
//
// Inputs:
//           alg - the options
//           sys - a linear system driven by white noise
//           problem - the reach problem
//
// Outputs:
//           S - the steps
//
// See also: LinProbSys::init_reach, LinProbSys::post

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's reach has the loop of the steps

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/algorithms/prob_standard.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "global/horizon_step.h"

#include <optional>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The steps: the laws at the end of the step before, from which the next one starts.
class ProbSteps {
  public:
    ProbSteps(const LinProbSys &sys, const ReachProblem<ProbZonotope> &problem,
              const ProbStandard &options)
        : sys_(&sys), options_(options), X0_(*problem.initial_set), U_(problem.input_set),
          steps_(priv_num_steps(problem.t_final, options.time_step)) {}

    /// The initial laws.
    ProbZonotope initial() const { return X0_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The number of steps.
    int step_count() const { return steps_; }

    /// The next step, none after the last.
    std::optional<Step<ProbZonotope>> next() {
        if (k_ >= steps_) {
            return std::nullopt;
        }
        step_ = k_++ == 0 ? sys_->init_reach(X0_, U_, options_) : sys_->post(*step_, U_, options_);
        return Step<ProbZonotope>{step_->time_point, step_->time_interval, options_.time_step};
    }

  private:
    const LinProbSys *sys_;
    ProbStandard options_;
    ProbZonotope X0_;
    std::optional<Zonotope> U_;
    int steps_;
    int k_ = 0;
    std::optional<ProbStep> step_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<ProbZonotope> ProbStandard::start(const LinProbSys &sys,
                                        const ReachProblem<ProbZonotope> &problem) const {
    // 1. the steps, whose size reaches the horizon
    return Steps<ProbZonotope>(ProbSteps(sys, problem, on_horizon(*this, problem.t_final)));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

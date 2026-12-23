// dae_linearization - the steps of the algorithm "linearization" of NonlinDASys::reach
//
// The first step starts at the initial set with the algebraic variables y made consistent with its
// center and the errors 0; each later step from the set at the end of the step before, its
// algebraic variables and the errors of its step. Each step has its own constant input (a row of
// problem.input, or the one given), and both its sets are reduced to zonotope_order.
//
// Syntax:
//           alg::Steps<> steps = alg.start(sys, problem, decomposition);
//           std::optional<alg::Step<>> step = steps.next();
//
// Inputs:
//           sys - the system
//           problem - initial_set, y0_guess, input_set, input, t_start and t_final
//           decomposition - the subsystems, or none
//
// Outputs:
//           step - the sets over the step and at its end, and the algebraic variables over it
//
// See also: dae_linearization.h, steps.h, priv_dae_lin_reach, NonlinDASys::reach
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Reachability analysis of nonlinear differential-algebraic
//        systems", IEEE TAC 59(2), 2014, pp. 371-383.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of steps from t_start to t_final.
int aux_num_steps(const ReachProblem<> &problem, double time_step) {
    return priv_num_steps(problem.t_final - problem.t_start, time_step);
}

/// The steps: the system and the problem, and the step before (its errors and its y).
class DaeLinearizationSteps {
  public:
    DaeLinearizationSteps(const NonlinDASys &sys, const ReachProblem<> &problem,
                          const DaeLinearization &options, const DaeDecomposition *decomposition)
        : sys_(&sys), problem_(problem), options_(options), decomposition_(decomposition),
          steps_(aux_num_steps(problem, options.time_step)) {}

    /// The initial set.
    Zonotope initial() const { return *problem_.initial_set; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The next step, none after the last.
    std::optional<Step<>> next() {
        // 1. the horizon is reached: no step
        if (k_ >= steps_) {
            return std::nullopt;
        }
        // 2. the first step, or a later one
        k_ == 0 ? first() : later();
        // 3. the next call gives the following step
        ++k_;
        // 4. the step, with the algebraic variables
        return Step<>{last_->time_point, last_->time_interval, options_.time_step, std::nullopt,
                      last_->algebraic};
    }

  private:
    /// The first step: y consistent with the center of the initial set, the errors 0.
    void first() {
        const Zonotope &R0 = *problem_.initial_set;
        const Tensor u_trans = priv_dae_input(problem_, R0.center(), sys_->input_dim(), 0);
        const Tensor u_star = problem_.input_set ? problem_.input_set->center() + u_trans : u_trans;
        const Tensor y0 =
            sys_->consistent_initial_state(R0.center(), *problem_.y0_guess, u_star).expand_dims(-1);
        last_ = priv_dae_lin_reach(*sys_, R0, y0, R0.center().expand_dims(-1).zeros_like(),
                                   y0.zeros_like(), problem_.input_set, u_trans, decomposition_,
                                   options_);
    }

    /// A later step: from the set at the end of the step before, with its y and errors, and both
    /// sets reduced.
    void later() {
        const DaeStep &before = *last_;
        const Tensor u_trans =
            priv_dae_input(problem_, before.time_point.center(), sys_->input_dim(), k_);
        DaeStep after = priv_dae_lin_reach(
            *sys_, before.time_point, before.algebraic.center().expand_dims(-1), before.error_x,
            before.error_y, problem_.input_set, u_trans, decomposition_, options_);
        after.time_point = after.time_point.reduce(options_.zonotope_order);
        after.time_interval = after.time_interval.reduce(options_.zonotope_order);
        // the sums of the reduction may overflow
        priv_check_finite(after.time_point);
        priv_check_finite(after.time_interval);
        last_ = std::move(after);
    }

    const NonlinDASys *sys_;
    ReachProblem<> problem_;
    DaeLinearization options_;
    const DaeDecomposition *decomposition_;
    int steps_;
    int k_ = 0;
    std::optional<DaeStep> last_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> DaeLinearization::start(const NonlinDASys &sys, const ReachProblem<> &problem,
                                const DaeDecomposition *decomposition) const {
    // 1. the number of steps and the problem
    return Steps<>(DaeLinearizationSteps(sys, problem, *this, decomposition));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// dae_linearization - the steps of the "linearization" algorithm of NonlinDASys::reach
//
// Each step adds the constraint to the flow and bounds what is left of y about its linearization by
// Krawczyk's operator, whose box enters the proven step of the nonlinear reach as an input
// (priv_dae_reach). The first step finds y consistent with the center of the initial set and the
// relation that holds it over the set; later steps start from the set at the end of the step before
// with its relation and bounds. Both sets of every step are reduced to zonotope_order. A
// decomposition into subsystems is accepted and not used: the proven step skips the zeros of the
// Hessians instead.
//
// Syntax:
//           alg::Steps<> steps = alg.start(sys, problem, decomposition);
//
// Inputs:
//           sys - the system
//           problem - initial_set, y0_guess, input_set, input, t_start and t_final
//           decomposition - the subsystems, not used
//
// Outputs:
//           step - the set at the end of the step, the set over it and y over the step
//
// See also: dae_linearization.h, steps.h, priv_dae_reach, NonlinDASys::reach
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Reachability analysis of nonlinear differential-algebraic
//        systems", IEEE Transactions on Automatic Control 59(2), 2014, pp. 371-383.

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
#include "global/horizon_step.h"

#include <optional>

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
                          const DaeLinearization &options)
        : sys_(&sys), problem_(problem), options_(options),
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
        last_ =
            priv_dae_reach_step(*sys_, R0, y0, nullptr, R0.center().expand_dims(-1).zeros_like(),
                                y0.zeros_like(), problem_.input_set, u_trans, options_);
    }

    /// A later step: from the set at the end of the step before, with its y and bounds.
    void later() {
        const DaeStep &before = *last_;
        const Tensor u_trans =
            priv_dae_input(problem_, before.time_point.center(), sys_->input_dim(), k_);
        last_ = priv_dae_reach_step(
            *sys_, before.time_point, before.algebraic.center().expand_dims(-1), &before.relation,
            before.error_x, before.error_y, problem_.input_set, u_trans, options_);
    }

    const NonlinDASys *sys_;
    ReachProblem<> problem_;
    DaeLinearization options_;
    int steps_;
    int k_ = 0;
    std::optional<DaeStep> last_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> DaeLinearization::start(const NonlinDASys &sys, const ReachProblem<> &problem,
                                const DaeDecomposition * /*decomposition*/) const {
    // 1. the number of steps and the problem; the steps reach t_final
    return Steps<>(
        DaeLinearizationSteps(sys, problem, on_horizon(*this, problem.t_final, problem.t_start)));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

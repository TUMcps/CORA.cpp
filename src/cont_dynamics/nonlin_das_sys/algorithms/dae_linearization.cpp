// dae_linearization - the steps of the algorithm "linearization" of NonlinDASys::reach
//
// The first step starts at the initial set with the algebraic variables y made consistent with its
// center and the errors 0; each later step from the set at the end of the step before, its
// algebraic variables and the errors of its step. Each step has its own constant input (a row of
// problem.input, or the one given), and both its sets are reduced to zonotope_order.
//
// Syntax:
//           alg::DaeLinearization::Steps steps = alg.start(sys, problem, decomposition);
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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/dae_linearization.h"
#include "cont_dynamics/linear_sys/private/priv.h"
#include "cont_dynamics/nonlin_das_sys/private/priv.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <memory>
#include <optional>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of steps from t_start to t_final.
int aux_num_steps(const ReachProblem<> &problem, double time_step) {
    return priv_num_steps(problem.t_final - problem.t_start, time_step);
}

} // namespace


// The state of the steps -------------------------------------------------------------------------

/// What the steps keep: the system and the problem, and the step before (its errors and its y).
struct DaeLinearization::Steps::Impl {
    const NonlinDASys &sys;
    ReachProblem<> problem;
    DaeLinearization alg;
    const DaeDecomposition *decomposition;
    int steps;
    int k = 0;
    std::optional<DaeStep> last;

    Impl(const NonlinDASys &s, const ReachProblem<> &p, const DaeLinearization &a,
         const DaeDecomposition *d)
        : sys(s), problem(p), alg(a), decomposition(d), steps(aux_num_steps(p, a.time_step)) {}

    /// The first step: y consistent with the center of the initial set, the errors 0.
    void first() {
        const Zonotope &R0 = *problem.initial_set;
        const Tensor u_trans = priv_dae_input(problem, R0.center(), sys.input_dim(), 0);
        const Tensor u_star = problem.input_set ? problem.input_set->center() + u_trans : u_trans;
        const Tensor y0 =
            sys.consistent_initial_state(R0.center(), *problem.y0_guess, u_star).expand_dims(-1);
        last = priv_dae_lin_reach(sys, R0, y0, R0.center().expand_dims(-1).zeros_like(),
                                  y0.zeros_like(), problem.input_set, u_trans, decomposition, alg);
    }

    /// A later step: from the set at the end of the step before, with its y and errors, and both
    /// sets reduced.
    void later() {
        const DaeStep &before = *last;
        const Tensor u_trans =
            priv_dae_input(problem, before.time_point.center(), sys.input_dim(), k);
        DaeStep after = priv_dae_lin_reach(
            sys, before.time_point, before.algebraic.center().expand_dims(-1), before.error_x,
            before.error_y, problem.input_set, u_trans, decomposition, alg);
        after.time_point = after.time_point.reduce(alg.zonotope_order);
        after.time_interval = after.time_interval.reduce(alg.zonotope_order);
        last = std::move(after);
    }
};


// ===========================================  MAIN  =========================================== //

DaeLinearization::Steps DaeLinearization::start(const NonlinDASys &sys,
                                                const ReachProblem<> &problem,
                                                const DaeDecomposition *decomposition) const {
    // 1. the number of steps and the problem
    return Steps(std::make_shared<Steps::Impl>(sys, problem, *this, decomposition));
}

Zonotope DaeLinearization::Steps::initial() const {
    // 1. the initial set
    return *impl_->problem.initial_set;
}

double DaeLinearization::Steps::time_step() const {
    // 1. the step size of the options
    return impl_->alg.time_step;
}

std::optional<Step<>> DaeLinearization::Steps::next() {
    // 1. the state of the steps
    Impl &s = *impl_;
    // 2. the horizon is reached: no step
    if (s.k >= s.steps) {
        return std::nullopt;
    }
    // 3. the first step, or a later one
    s.k == 0 ? s.first() : s.later();
    // 4. the next call gives the following step
    ++s.k;
    // 5. the step, with the algebraic variables
    return Step<>{s.last->time_point, s.last->time_interval, s.alg.time_step, std::nullopt,
                  s.last->algebraic};
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

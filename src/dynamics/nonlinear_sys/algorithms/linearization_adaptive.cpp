// linearization_adaptive - the steps of the algorithm "lin-adaptive" of NonlinearSys::reach
//
// Steps until the end time, each of a size the algorithm chooses (priv_lin_reach_adaptive), from
// the set at the end of the step before. Both sets of a step are reduced adaptively, the one at its
// end at zeta_z and the one over it at five times zeta_z. The analysis stops, with a warning, if
// the step size shrinks so that the rest of the time span would take more than 10^9 times the last
// ten steps. The time is exact (ExactTime, a rational); a step's time is it rounded to nearest.
//
// Syntax:
//           alg::Steps<> steps = alg.start(sys, problem);
//           std::optional<alg::Step<>> step = steps.next();
//
// Inputs:
//           sys - the system
//           problem - the initial set (one zonotope), the input set, t_final
//
// Outputs:
//           step - time_interval over [time - length, time], time_point at time
//
// See also: linearization_adaptive.h, steps.h, priv_lin_reach_adaptive, NonlinearSys::reach
//
// References:
//    [1] L. Wetzlinger, M. Althoff, N. Kochdumper. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", NAHS 2022.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/reach_adaptive.m
// CORA: contDynamics/@nonlinearSys/initReach_adaptive.m
// CORALean: ContDynamics/NonlinearSys/Operations/ReachAdaptiveFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"

#include <optional>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The input set: the given one, or the input 0 for a system with inputs and no input set.
std::optional<Zonotope> aux_input_set(const NonlinearSys &sys, const ReachProblem<> &problem) {
    if (sys.input_dim() > 0 && !problem.input_set) {
        const Tensor &like = problem.initial_set->center();
        return Zonotope(like.zeros_like({sys.input_dim()}), like.zeros_like({0, sys.input_dim()}));
    }
    return problem.input_set;
}

/// The steps: the system and the tuning, and the state that the tuning carries.
class LinearizationAdaptiveSteps {
  public:
    LinearizationAdaptiveSteps(const NonlinearSys &sys, const ReachProblem<> &problem,
                               const LinearizationAdaptive &options)
        : sys_(&sys), options_(options), U_(aux_input_set(sys, problem)), X0_(*problem.initial_set),
          t_final_(problem.t_final), st_(X0_, sys.dim(), 0.0) {}

    /// The initial set.
    Zonotope initial() const { return X0_; }

    /// The next step with the step size that the tuning chose, none at the end of the horizon.
    std::optional<Step<>> next() {
        // 1. the analysis ends at the horizon; it fails where the step sizes converge to 0 before
        if (!priv_adaptive_continues(st_.steps, st_.t, t_final_)) {
            priv_check_horizon_reached(st_.t, t_final_);
            return std::nullopt;
        }
        // 2. the step of the tuned size
        st_ = priv_lin_reach_adaptive(*sys_, U_, options_, t_final_, st_);
        // 3. both sets reduced for the next step
        st_.R = st_.R.reduce_adaptive(options_.zeta_z);
        st_.Rti = st_.Rti.reduce_adaptive(options_.zeta_z * 5);
        // 4. the step: its sets, its length and the exact time at its end
        return Step<>{st_.R, st_.Rti, st_.time_step, st_.t.nearest()};
    }

  private:
    const NonlinearSys *sys_;
    LinearizationAdaptive options_;
    std::optional<Zonotope> U_;
    Zonotope X0_;
    double t_final_;
    AdaptiveState st_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> LinearizationAdaptive::start(const NonlinearSys &sys, const ReachProblem<> &problem) const {
    // 1. a horizon that the loop can step over
    priv_check_adaptive_horizon(problem.t_final);
    // 2. the state before the first step (linReachAdaptiveInit)
    return Steps<>(LinearizationAdaptiveSteps(sys, problem, *this));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

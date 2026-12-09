// linearization_adaptive - the steps of the algorithm "lin-adaptive" of NonlinearSys::reach
//
// Steps until the end time, each of a size the algorithm chooses (priv_lin_reach_adaptive), from
// the set at the end of the step before. Both sets of a step are reduced adaptively, the one at its
// end at zeta_z and the one over it at five times zeta_z. The analysis stops, with a warning, if
// the step size shrinks so that the rest of the time span would take more than 10^9 times the last
// ten steps. The time is exact (ExactTime, a rational); a step's time is it rounded to nearest.
//
// Syntax:
//           alg::LinearizationAdaptive::Steps steps = alg.start(sys, problem);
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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/reach_adaptive.m
// CORALean: ContDynamics/NonlinearSys/Operations/ReachAdaptiveFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/linearization_adaptive.h"
#include "cont_dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <memory>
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

} // namespace


// The state of the steps -------------------------------------------------------------------------

/// What the steps keep: the system and the tuning, and the state that the tuning carries.
struct LinearizationAdaptive::Steps::Impl {
    const NonlinearSys &sys;
    LinearizationAdaptive alg;
    std::optional<Zonotope> U;
    Zonotope X0;
    double t_final;
    AdaptiveState st;

    Impl(const NonlinearSys &s, const ReachProblem<> &problem, const LinearizationAdaptive &a)
        : sys(s), alg(a), U(aux_input_set(s, problem)), X0(*problem.initial_set),
          t_final(problem.t_final), st(X0, s.dim(), 0.0) {}
};


// ===========================================  MAIN  =========================================== //

LinearizationAdaptive::Steps LinearizationAdaptive::start(const NonlinearSys &sys,
                                                          const ReachProblem<> &problem) const {
    // 1. the state before the first step (linReachAdaptiveInit)
    return Steps(std::make_shared<Steps::Impl>(sys, problem, *this));
}

Zonotope LinearizationAdaptive::Steps::initial() const {
    // 1. the initial set
    return impl_->X0;
}

std::optional<Step<>> LinearizationAdaptive::Steps::next() {
    // 1. the state of the steps
    Impl &s = *impl_;
    // 2. the analysis ends at the horizon, or where the step sizes have not converged
    if (!priv_adaptive_continues(s.st.steps, s.st.t, s.t_final)) {
        return std::nullopt;
    }
    // 3. the step of the tuned size
    s.st = priv_lin_reach_adaptive(s.sys, s.U, s.alg, s.t_final, s.st);
    // 4. both sets reduced for the next step
    s.st.R = s.st.R.reduce_adaptive(s.alg.zeta_z);
    s.st.Rti = s.st.Rti.reduce_adaptive(s.alg.zeta_z * 5);
    // 5. the step: its sets, its length and the exact time at its end
    return Step<>{s.st.R, s.st.Rti, s.st.time_step, s.st.t.nearest()};
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

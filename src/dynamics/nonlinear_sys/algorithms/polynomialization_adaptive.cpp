// polynomialization_adaptive - the steps of the algorithm "poly-adaptive" of NonlinearSys::reach
//
// Steps until the end time, each of a size the algorithm chooses (priv_lin_reach_poly_adaptive),
// from the set at the end of the step before. A set whose independent part is too large against the
// dependent one is restructured before its step. After a step the set at its end is reduced
// adaptively at zeta_z and then to max_dep_gen_order * n dependent generators, the one over it at
// five times zeta_z. The analysis stops, with a warning, if the step size shrinks so that the rest
// of the time span would take more than 10^9 times the last ten steps. The restructuring stands in
// for a reduction by PCA (docs/cora-differences.md).
//
// Syntax:
//           alg::Steps<sets::PolyZonotope> steps = alg.start(sys, problem);
//           std::optional<alg::Step<sets::PolyZonotope>> step = steps.next();
//
// Inputs:
//           sys - the system
//           problem - the initial set (one polynomial zonotope), the input set, t_final
//
// Outputs:
//           step - time_interval over [time - length, time], time_point at time
//
// See also: polynomialization_adaptive.h, steps.h, priv_lin_reach_poly_adaptive,
//           NonlinearSys::reach

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/reach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization_adaptive.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"

#include <algorithm>
#include <optional>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the third derivatives of f are all identically zero (thirdOrderTensorempty).
bool aux_third_order_empty(const NonlinearSys &sys, const PolyZonotope &X0,
                           const std::optional<Zonotope> &U) {
    const Tensor x = X0.center().expand_dims(-1);
    const std::optional<Range> u = sys.input_dim() > 0
                                       ? std::optional<Range>(Range(U->center().expand_dims(-1)))
                                       : std::nullopt;
    const auto T = sys.third_order_enclosure(Range(x), u);
    return std::none_of(T.begin(), T.end(), [](const auto &e) { return e.has_value(); });
}

/// The input set: the given one, or the input 0 for a system with inputs and no input set.
std::optional<Zonotope> aux_input_set(const NonlinearSys &sys,
                                      const ReachProblem<PolyZonotope> &problem) {
    if (sys.input_dim() > 0 && !problem.input_set) {
        const Tensor &like = problem.initial_set->center();
        return Zonotope(like.zeros_like({sys.input_dim()}), like.zeros_like({0, sys.input_dim()}));
    }
    return problem.input_set;
}

/// The steps: the state that the tuning carries from step to step.
class PolynomializationAdaptiveSteps {
  public:
    PolynomializationAdaptiveSteps(const NonlinearSys &sys,
                                   const ReachProblem<PolyZonotope> &problem,
                                   const PolynomializationAdaptive &options)
        : sys_(&sys), options_(options), X0_(*problem.initial_set), U_(aux_input_set(sys, problem)),
          t_final_(problem.t_final), third_order_empty_(aux_third_order_empty(sys, X0_, U_)),
          st_(X0_, sys.dim(), 0.0) {}

    /// The initial set.
    PolyZonotope initial() const { return X0_; }

    /// The next step with the step size that the tuning chose, none at the end of the horizon.
    std::optional<Step<PolyZonotope>> next() {
        // 1. the analysis ends at the horizon; it fails where the step sizes converge to 0 before
        if (!priv_adaptive_continues(st_.steps, st_.t, t_final_)) {
            priv_check_horizon_reached(st_.t, t_final_);
            return std::nullopt;
        }
        // 2. a set whose independent part is too large is restructured
        if (priv_volume_ratio_exceeds(st_.R, options_.max_poly_zono_ratio)) {
            st_.R = priv_restructure(st_.R);
        }
        // 3. the step of the tuned size
        st_ = priv_lin_reach_poly_adaptive(*sys_, U_, options_, third_order_empty_, t_final_, st_);
        // 4. both sets reduced for the next step
        st_.R = priv_reduce_only_dep(priv_reduce_adaptive_poly(st_.R, options_.zeta_z),
                                     options_.max_dep_gen_order);
        st_.Rti = priv_reduce_adaptive_poly(st_.Rti, options_.zeta_z * 5);
        // 5. the step: its sets, its length and the exact time at its end
        return Step<PolyZonotope>{st_.R, st_.Rti, st_.time_step, st_.t.nearest()};
    }

  private:
    const NonlinearSys *sys_;
    PolynomializationAdaptive options_;
    PolyZonotope X0_;
    std::optional<Zonotope> U_;
    double t_final_;
    bool third_order_empty_;
    PolyAdaptiveState st_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<PolyZonotope>
PolynomializationAdaptive::start(const NonlinearSys &sys,
                                 const ReachProblem<PolyZonotope> &problem) const {
    // 1. a horizon that the loop can step over
    priv_check_adaptive_horizon(problem.t_final);
    // 2. the state before the first step (linReachPolyAdaptiveInit)
    return Steps<PolyZonotope>(PolynomializationAdaptiveSteps(sys, problem, *this));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// standard - the steps of the algorithm "standard" of LinearSys::reach
//
// For one system and one zonotope in float64 on the CPU without a gradient: the proven steps of
// priv_reach_standard_sound. Else, without a proof and with a warning, the recurrence of
// StandardStepper: every step encloses the time-point set X_k and e^{A dt} X_k again and adds F
// X_k; with inputs the affine solution of the first step, with the curvature of the constant input,
// is propagated by e^{A dt} and the input solutions accumulate. linear_step = coralean: the float
// steps of FloatStepper::Run.
//
// The sets keep the class of the initial set: a polynomial zonotope stays one (enclose is then
// PolyZonotope::enclose, and the input solutions, zonotopes, are added).
//
// Syntax:
//           alg::Steps<> steps = alg.start(sys, problem);
//           alg::Steps<PolyZonotope> steps = alg.start(sys, poly_problem);
//           std::optional<alg::Step<>> step = steps.next();
//
// Inputs:
//           sys - the system
//           problem - initial_set, input_set (none: no input) and t_final
//           poly_problem - the same with initial_set a polynomial zonotope
//
// Outputs:
//           step - the set at the end of the step and the set over it
//
// See also: standard.h, steps.h, LinearSys::reach
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       08-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv_float_step.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "dynamics/linear_sys/private/priv_standard_stepper.h"
#include "global/horizon_step.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps of the verified float implementation --------------------------------------------------

/// The input set in the state space, B U (none: the point 0).
Zonotope aux_state_input(const LinearSys &sys, const ReachProblem<> &problem) {
    if (!problem.input_set) {
        const Tensor zero = problem.initial_set->center().zeros_like();
        return Zonotope(zero, zero.zeros_like({0, sys.dim()}));
    }
    return sys.B() ? problem.input_set->linear_map(*sys.B()) : *problem.input_set;
}

/// The steps of the verified float implementation (linear_step = coralean): the matrices of the
/// step once, then the windows and the sets at the ends of the steps. One departure from
/// CORALean, which returns them: sets that are not finite are refused.
class FloatSteps {
  public:
    FloatSteps(const LinearSys &sys, const ReachProblem<> &problem, const Standard &options)
        : stepper_(
              std::make_unique<FloatStepper>(sys.A(), options.time_step, options.taylor_terms)),
          steps_(priv_num_steps(problem.t_final, options.time_step)), dt_(options.time_step),
          start_(*problem.initial_set) {
        if (!(sys.A().ndim() == 2 && start_.center().ndim() == 1)) {
            CORA_FAIL(Error::not_supported,
                      "linear_step = coralean takes one system and one initial set, not a "
                      "batch");
        }
        if (!stepper_->admissible()) {
            CORA_FAIL(Error::wrong_value, "no Taylor order admits the step; shorten the time step");
        }
        run_.emplace(stepper_->run(aux_state_input(sys, problem), start_, options.zonotope_order));
    }

    /// The initial set.
    Zonotope initial() const { return start_; }

    /// The step size.
    double time_step() const { return dt_; }

    /// The number of steps.
    int step_count() const { return steps_; }

    /// The next step, none after the last.
    std::optional<Step<>> next() {
        if (k_ >= steps_) {
            return std::nullopt;
        }
        ++k_;
        Zonotope window = run_->next();
        std::optional<Step<>> step(std::in_place, run_->time_point(), std::move(window), dt_);
        // sets with NaN or infinity enclose nothing
        sets::priv_check_finite(step->time_point);
        sets::priv_check_finite(*step->time_interval);
        return step;
    }

  private:
    std::unique_ptr<FloatStepper> stepper_;
    int steps_;
    double dt_;
    Zonotope start_;
    std::optional<FloatStepper::Run> run_;
    int k_ = 0;
};


// The proven steps ------------------------------------------------------------------------

/// The steps of one system from one zonotope, sound with their rounding.
class SoundSteps {
  public:
    SoundSteps(const LinearSys &sys, const ReachProblem<> &problem, const Standard &options)
        : run_(sys, *problem.initial_set, problem.input_set, options.time_step, problem.t_final,
               options.zonotope_order, options.curvature),
          steps_(priv_num_steps(problem.t_final, options.time_step)), dt_(options.time_step),
          start_(*problem.initial_set) {}

    /// The initial set.
    Zonotope initial() const { return start_; }

    /// The step size.
    double time_step() const { return dt_; }

    /// The number of steps.
    int step_count() const { return steps_; }

    /// The sets hold every state with their rounding errors.
    bool proven() const { return true; }

    /// The next step, none after the last.
    std::optional<Step<>> next() {
        if (k_ >= steps_) {
            return std::nullopt;
        }
        ++k_;
        Zonotope interval = run_.next();
        return std::optional<Step<>>(std::in_place, run_.time_point(), std::move(interval), dt_);
    }

  private:
    StandardSoundSteps run_;
    int steps_;
    double dt_;
    Zonotope start_;
    int k_ = 0;
};


// The recurrence ----------------------------------------------------------------------------------

/// Tells once per obstacle and process that the recurrence runs in place of the proven steps.
void aux_warn_unproven(const char *obstacle) {
    static std::mutex mutex;
    static std::set<std::string> told;
    {
        const std::scoped_lock lock(mutex);
        if (!told.insert(obstacle).second) {
            return;
        }
    }
    warn(Warning::unsound,
         std::string("the proven steps do not take ") + obstacle +
             " yet; the recurrence runs instead: its sets are not proven (proven is false), leave "
             "out the rounding errors and can differ from those of one system and one zonotope in "
             "float64 on the CPU without a gradient");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> Standard::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the step whose steps reach t_final
    const Standard alg = on_horizon(*this, problem.t_final);
    // 2. the steps of the verified float implementation, if asked for
    if (linear_step == LinearStep::coralean) {
        return Steps<>(FloatSteps(sys, problem, alg));
    }
    // 3. what keeps the proven steps from reading the problem
    const char *obstacle =
        priv_standard_sound_obstacle(sys, *problem.initial_set, problem.input_set);
    // 4. nothing: the proven steps
    if (obstacle == nullptr) {
        return Steps<>(SoundSteps(sys, problem, alg));
    }
    // 5. else, with a warning, the recurrence: the matrices of the step and the inputs, once
    aux_warn_unproven(obstacle);
    return Steps<>(StandardStepper<Zonotope>(sys, problem, alg));
}

Steps<PolyZonotope> Standard::start(const LinearSys &sys,
                                    const ReachProblem<PolyZonotope> &problem) const {
    // 1. the verified float steps take zonotopes only
    if (linear_step == LinearStep::coralean) {
        CORA_FAIL(Error::not_supported,
                  "linear_step = coralean propagates zonotopes only; use linear_step = "
                  "closed_form for a PolyZonotope, or convert it: Zonotope(X0)");
    }
    // 2. the proven steps take zonotopes only: the recurrence, with a warning
    aux_warn_unproven("a polynomial zonotope");
    return Steps<PolyZonotope>(
        StandardStepper<PolyZonotope>(sys, problem, on_horizon(*this, problem.t_final)));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// standard - the steps of the algorithm "standard" of LinearSys::reach
//
// For one system and one zonotope in float64 on the CPU without a gradient: the proven steps of
// priv_reach_standard_sound. Else, and from a polynomial zonotope, the unproven recurrence of
// priv_reach_standard_recurrence, with a warning.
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
// See also: standard.h, priv_reach_standard_recurrence.h, LinearSys::reach
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       08-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's steps are those of priv_reach_standard, without the rounding errors
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/Operations/ReachStandardSoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/reduction_scope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_reach_standard_recurrence.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "global/horizon_step.h"

#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The proven steps ------------------------------------------------------------------------

/// The proven steps of one system from one zonotope.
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

    /// The steps have a proof.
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

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> Standard::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the terms c and E are inputs here; the step whose steps reach t_final
    priv_require_canonical(sys);
    const Standard alg = on_horizon(*this, problem.t_final);
    // 2. what keeps the proven steps from reading the problem
    const char *obstacle =
        priv_standard_sound_obstacle(sys, *problem.initial_set, problem.input_set);
    // 3. nothing, and Girard's reduction, which is part of them: the proven steps
    if (obstacle == nullptr && current_reduction_scope() == nullptr) {
        return Steps<>(SoundSteps(sys, problem, alg));
    }
    // 4. else the recurrence, which warns of an obstacle
    return priv_standard_recurrence(sys, problem, alg, obstacle);
}

Steps<PolyZonotope> Standard::start(const LinearSys &sys,
                                    const ReachProblem<PolyZonotope> &problem) const {
    // 1. the terms c and E are inputs here
    priv_require_canonical(sys);
    // 2. the proven steps take zonotopes only: the recurrence
    return priv_standard_recurrence(sys, problem, on_horizon(*this, problem.t_final));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

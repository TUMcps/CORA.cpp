// standard - the steps of the algorithm "standard" of LinearSys::reach
//
// Every step propagates the time-point set X_k and encloses it again:
//    X_{k+1} = e^{A dt} X_k;   H = linear_combination(X_k, X_{k+1});   C = F X_k;   R_k = H + C
//
// With inputs the affine solution Hti of the first step is propagated and
// the time-varying input solution PU accumulates as a zonotope, both reduced to zonotope_order:
//    Htp <- e^{A dt} Htp + Pu;  Hti <- e^{A dt} Hti + Pu;  PU <- PU + e^{A dt k} PU_1
//    R_k = Hti + PU + C_input;  timePoint_k = Htp + PU
//
// With linear_step = coralean the steps are those of the verified float implementation of x' = A x
// + u with u in B U (FloatStepper::Run), for one system and one initial set. The sets keep the
// class of the initial set: a polynomial zonotope stays one (enclose is then PolyZonotope::enclose,
// and the input solutions, zonotopes, are added); linear_step = coralean takes zonotopes only.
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       08-December-2026
// Last update:   14-December-2026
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

#include <memory>
#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps of the matrix exponential -------------------------------------------------------------

/// The steps of the algorithm on sets of the class S: e^{A dt}, the curvature matrix, the input
/// solution of one step, and the sets that the next step starts from.
template <class S>
    requires StandardOperations::all<S>
class StandardStepper {
  public:
    StandardStepper(const LinearSys &sys, const ReachProblem<S> &problem, const Standard &options)
        : options_(options), e_adt_((sys.A() * options.time_step).expm()),
          F_(sys.correction_matrix_state(options.time_step, options.taylor_terms)),
          steps_(priv_num_steps(problem.t_final, options.time_step)),
          // the identity map broadcasts the initial set to a batch of systems
          X_(problem.initial_set->linear_map(e_adt_.eye_like())), Htp_(X_), Hti_(X_) {
        if (problem.input_set) {
            in_ = sys.input_solution(*problem.input_set, options.time_step, options.taylor_terms);
            PUnext_ = in_->PU;
            PU_ = in_->PU;
        }
    }

    /// The initial set, broadcast to the batch of systems.
    S initial() const { return X_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The number of steps.
    int step_count() const { return steps_; }

    /// The next step, none after the last.
    std::optional<Step<S>> next() {
        // 1. the horizon is reached: no step
        if (k_ >= steps_) {
            return std::nullopt;
        }
        // 2. the step, with the input solution if there is an input set, and then the next one
        const int k = k_++;
        return in_ ? with_input(k) : without_input();
    }

  private:
    /// The step without input: propagate the set, enclose both, and enlarge by the curvature.
    std::optional<Step<S>> without_input() {
        S Xnext = X_.linear_map(e_adt_);
        const S H = priv_enclose(X_, Xnext);
        const S C = X_.linear_map(F_);
        X_ = Xnext;
        // the step is built in the optional: a step is not moved from one to the other
        return std::optional<Step<S>>(std::in_place, std::move(Xnext), H.plus(C),
                                      options_.time_step);
    }

    /// The step with input: the affine solutions of the time point and of the interval, mapped on
    /// from the first step, and the time-varying input solution of one more step.
    std::optional<Step<S>> with_input(int k) {
        if (k == 0) {
            Htp_ = X_.linear_map(e_adt_) + in_->Pu;
            Hti_ = priv_enclose(X_, Htp_).plus(X_.linear_map(F_));
        } else {
            Htp_ = (Htp_.linear_map(e_adt_) + in_->Pu).reduce(options_.zonotope_order);
            Hti_ = (Hti_.linear_map(e_adt_) + in_->Pu).reduce(options_.zonotope_order);
            PUnext_ = PUnext_->linear_map(e_adt_);
            PU_ = PU_->plus(*PUnext_).reduce(options_.zonotope_order);
        }
        return std::optional<Step<S>>(std::in_place, Htp_.plus(*PU_),
                                      Hti_.plus(*PU_).plus(in_->Cinput), options_.time_step);
    }

    Standard options_;
    Tensor e_adt_;
    Interval F_;
    int steps_;
    std::optional<InputSolution> in_;
    int k_ = 0;
    // the time-point set (without input), or the affine solutions (with)
    S X_, Htp_, Hti_;
    // the input solution of the step and its sum (with input)
    std::optional<Zonotope> PUnext_, PU_;
};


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
/// step once, then the windows and the sets at the ends of the steps.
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
        return std::optional<Step<>>(std::in_place, run_->time_point(), std::move(window), dt_);
    }

  private:
    std::unique_ptr<FloatStepper> stepper_;
    int steps_;
    double dt_;
    Zonotope start_;
    std::optional<FloatStepper::Run> run_;
    int k_ = 0;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> Standard::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the steps of the verified float implementation, if chosen
    if (linear_step == LinearStep::coralean) {
        return Steps<>(FloatSteps(sys, problem, *this));
    }
    // 2. the matrices of the step and the input solution, once for every step
    return Steps<>(StandardStepper<Zonotope>(sys, problem, *this));
}

Steps<PolyZonotope> Standard::start(const LinearSys &sys,
                                    const ReachProblem<PolyZonotope> &problem) const {
    // 1. the verified float steps take zonotopes only
    if (linear_step == LinearStep::coralean) {
        CORA_FAIL(Error::not_supported,
                  "linear_step = coralean propagates zonotopes only; use linear_step = "
                  "closed_form for a PolyZonotope, or convert it: Zonotope(X0)");
    }
    // 2. the matrices of the step and the input solution, once for every step
    return Steps<PolyZonotope>(StandardStepper<PolyZonotope>(sys, problem, *this));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

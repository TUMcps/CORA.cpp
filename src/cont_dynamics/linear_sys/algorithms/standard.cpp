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
// Syntax:
//           alg::Steps<> steps = alg.start(sys, problem);
//           std::optional<alg::Step<>> step = steps.next();
//
// Inputs:
//           sys - the system
//           problem - initial_set, input_set (none: no input) and t_final
//
// Outputs:
//           step - the set at the end of the step and the set over it
//
// See also: standard.h, steps.h, LinearSys::reach
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/standard.h"
#include "cont_dynamics/linear_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms/steps.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The steps of the algorithm: e^{A dt}, the curvature matrix, the input solution of one step, and
/// the sets that the next step starts from.
class StandardStepper {
  public:
    StandardStepper(const LinearSys &sys, const ReachProblem<> &problem, const Standard &options)
        : options_(options), e_adt_((sys.A() * options.time_step).expm()),
          F_(sys.correction_matrix_state(options.time_step, options.taylor_terms)),
          steps_(priv_num_steps(problem.t_final, options.time_step)),
          // the identity map broadcasts the initial set to a batch of systems
          X_(problem.initial_set->linear_map(e_adt_.eye_like())), Htp_(X_), Hti_(X_), PUnext_(X_),
          PU_(X_) {
        if (problem.input_set) {
            in_ = sys.input_solution(*problem.input_set, options.time_step, options.taylor_terms);
            PUnext_ = in_->PU;
            PU_ = in_->PU;
        }
    }

    /// The initial set, broadcast to the batch of systems.
    Zonotope initial() const { return X_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The number of steps.
    int step_count() const { return steps_; }

    /// The next step, none after the last.
    std::optional<Step<>> next() {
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
    std::optional<Step<>> without_input() {
        Zonotope Xnext = X_.linear_map(e_adt_);
        const Zonotope H = X_.linear_combination(Xnext);
        const Zonotope C = X_.linear_map(F_);
        X_ = Xnext;
        // the step is built in the optional: a step is not moved from one to the other
        return std::optional<Step<>>(std::in_place, std::move(Xnext), H.plus(C),
                                     options_.time_step);
    }

    /// The step with input: the affine solutions of the time point and of the interval, mapped on
    /// from the first step, and the time-varying input solution of one more step.
    std::optional<Step<>> with_input(int k) {
        if (k == 0) {
            Htp_ = X_.linear_map(e_adt_) + in_->Pu;
            Hti_ = X_.linear_combination(Htp_).plus(X_.linear_map(F_));
        } else {
            Htp_ = (Htp_.linear_map(e_adt_) + in_->Pu).reduce(options_.zonotope_order);
            Hti_ = (Hti_.linear_map(e_adt_) + in_->Pu).reduce(options_.zonotope_order);
            PUnext_ = PUnext_.linear_map(e_adt_);
            PU_ = PU_.plus(PUnext_).reduce(options_.zonotope_order);
        }
        return std::optional<Step<>>(std::in_place, Htp_.plus(PU_),
                                     Hti_.plus(PU_).plus(in_->Cinput), options_.time_step);
    }

    Standard options_;
    Tensor e_adt_;
    Interval F_;
    int steps_;
    std::optional<InputSolution> in_;
    int k_ = 0;
    // the time-point set (without input), or the affine solutions and the input solution (with)
    Zonotope X_, Htp_, Hti_, PUnext_, PU_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> Standard::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the matrices of the step and the input solution, once for every step
    return Steps<>(StandardStepper(sys, problem, *this));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

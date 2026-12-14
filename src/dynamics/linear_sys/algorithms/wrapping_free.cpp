// wrapping_free - the steps of the algorithm "wrapping-free" of LinearSys::reach
//
// The first step's enclosure is computed once and mapped forward:
//    R_0 = linear_combination(X0, e^{A dt} X0) + F X0;   R_k = e^{A k dt} R_0
//
// With inputs Hti and Htp are propagated, and the time-varying input solution accumulates as a
// box, so the sets keep their size:
//    PU <- PU + [e^{A dt k} PU_1];  R_k = Hti + PU + C_input;  timePoint_k = Htp + PU
//
// The sets keep the class of the initial set: a polynomial zonotope stays one (its enclose
// encloses the first step), and the input solutions, zonotopes, are added.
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
// See also: wrapping_free.h, steps.h, LinearSys::reach
//
// References:
//    [1] A. Girard, C. Le Guernic, O. Maler. "Efficient computation of reachable sets of linear
//        time-invariant systems with inputs", HSCC 2006, LNCS 3927, pp. 257-271.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_wrappingfree.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"

#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The steps of the algorithm on sets of the class S: e^{A dt}, the first step's enclosure and
/// the sets that the next step starts from.
template <class S>
    requires WrappingFreeOperations::all<S>
class WrappingFreeSteps {
  public:
    WrappingFreeSteps(const LinearSys &sys, const ReachProblem<S> &problem,
                      const WrappingFree &options)
        : options_(options), e_adt_((sys.A() * options.time_step).expm()),
          F_(sys.correction_matrix_state(options.time_step, options.taylor_terms)),
          steps_(priv_num_steps(problem.t_final, options.time_step)),
          // the identity map broadcasts the initial set to a batch of systems
          X0_(*problem.initial_set), X_(X0_.linear_map(e_adt_.eye_like())), R0_(X_), Htp_(X_),
          Hti_(X_), e_akdt_(e_adt_.eye_like()) {
        if (problem.input_set) {
            in_ = sys.input_solution(*problem.input_set, options.time_step, options.taylor_terms);
            PUnext_ = in_->PU;
            PUrad_ = in_->PU.interval().half_width(); // the time-varying solution, a box around 0
        } else {
            R0_ = priv_enclose(X0_, X0_.linear_map(e_adt_)).plus(X0_.linear_map(F_));
        }
    }

    /// The initial set, broadcast to the batch of systems.
    S initial() const { return X_; }

    /// The step size.
    double time_step() const { return options_.time_step; }

    /// The next step, none after the last.
    std::optional<Step<S>> next() {
        // 1. the horizon is reached: no step
        if (k_ >= steps_) {
            return std::nullopt;
        }
        // 2. the step, with the input solution if there is an input set
        Step<S> step = in_ ? with_input() : without_input();
        // 3. the next call gives the following step
        ++k_;
        return step;
    }

  private:
    /// The step without input: the enclosure of the first step mapped by e^{A k dt}.
    Step<S> without_input() {
        S interval = R0_.linear_map(e_akdt_);
        e_akdt_ = e_akdt_.matmul(e_adt_);
        return {X0_.linear_map(e_akdt_), std::move(interval), options_.time_step};
    }

    /// The step with input: the affine solutions, and the input solution as a box.
    Step<S> with_input() {
        if (k_ == 0) {
            Htp_ = X_.linear_map(e_adt_) + in_->Pu;
            Hti_ = priv_enclose(X_, Htp_).plus(X_.linear_map(F_));
            return {Htp_.plus(in_->PU), Hti_.plus(in_->PU).plus(in_->Cinput), options_.time_step};
        }
        Hti_ = Hti_.linear_map(e_adt_) + in_->Pu;
        Htp_ = Htp_.linear_map(e_adt_) + in_->Pu;
        PUnext_ = PUnext_->linear_map(e_adt_);
        PUrad_ = PUrad_ + PUnext_->interval().half_width();
        const Zonotope PU = priv_box(PUrad_.expand_dims(-1));
        return {Htp_.plus(PU), Hti_.plus(PU).plus(in_->Cinput), options_.time_step};
    }

    WrappingFree options_;
    Tensor e_adt_;
    Interval F_;
    int steps_;
    std::optional<InputSolution> in_;
    int k_ = 0;
    S X0_, X_, R0_, Htp_, Hti_;
    std::optional<Zonotope> PUnext_; // the input solution of the step (with input)
    Tensor e_akdt_, PUrad_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> WrappingFree::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the matrices of the step and the input solution, once for every step
    return Steps<>(WrappingFreeSteps<Zonotope>(sys, problem, *this));
}

Steps<PolyZonotope> WrappingFree::start(const LinearSys &sys,
                                        const ReachProblem<PolyZonotope> &problem) const {
    // 1. the same steps on the polynomial zonotope
    return Steps<PolyZonotope>(WrappingFreeSteps<PolyZonotope>(sys, problem, *this));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

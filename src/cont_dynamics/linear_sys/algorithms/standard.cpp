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
//           alg::Standard::Steps steps = alg.start(sys, problem);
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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/standard.h"
#include "cont_dynamics/linear_sys/private/priv.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <memory>
#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The initial set mapped by the identity: it broadcasts to a batch of systems.
Zonotope aux_broadcast(const Zonotope &X0, const Tensor &e_adt) {
    return X0.linear_map(e_adt.eye_like());
}

} // namespace


// The state of the steps -------------------------------------------------------------------------

/// What the steps keep: e^{A dt}, the curvature matrix, the input solution of one step, and the
/// sets that the next step starts from.
struct Standard::Steps::Impl {
    Standard alg;
    Tensor e_adt;
    Interval F;
    int steps;
    std::optional<InputSolution> in;
    int k = 0;
    // the time-point set (without input), or the affine solutions and the input solution (with)
    Zonotope X, Htp, Hti, PUnext, PU;

    Impl(const LinearSys &sys, const ReachProblem<> &problem, const Standard &a)
        : alg(a), e_adt((sys.A() * a.time_step).expm()),
          F(sys.correction_matrix_state(a.time_step, a.taylor_terms)),
          steps(priv_num_steps(problem.t_final, a.time_step)),
          X(aux_broadcast(*problem.initial_set, e_adt)), Htp(X), Hti(X), PUnext(X), PU(X) {
        if (problem.input_set) {
            in = sys.input_solution(*problem.input_set, a.time_step, a.taylor_terms);
            PUnext = in->PU;
            PU = in->PU;
        }
    }

    /// The step without input: propagate the set, enclose both, and enlarge by the curvature.
    Step<> without_input() {
        const Zonotope Xnext = X.linear_map(e_adt);
        const Zonotope H = X.linear_combination(Xnext);
        const Zonotope C = X.linear_map(F);
        Step<> step{Xnext, H.plus(C), alg.time_step};
        X = Xnext;
        return step;
    }

    /// The step with input: the affine solutions of the time point and of the interval, mapped on
    /// from the first step, and the time-varying input solution of one more step.
    Step<> with_input() {
        if (k == 0) {
            Htp = X.linear_map(e_adt) + in->Pu;
            Hti = X.linear_combination(Htp).plus(X.linear_map(F));
        } else {
            Htp = (Htp.linear_map(e_adt) + in->Pu).reduce(alg.zonotope_order);
            Hti = (Hti.linear_map(e_adt) + in->Pu).reduce(alg.zonotope_order);
            PUnext = PUnext.linear_map(e_adt);
            PU = PU.plus(PUnext).reduce(alg.zonotope_order);
        }
        return {Htp.plus(PU), Hti.plus(PU).plus(in->Cinput), alg.time_step};
    }
};


// ===========================================  MAIN  =========================================== //

Standard::Steps Standard::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the matrices of the step and the input solution, once for every step
    return Steps(std::make_shared<Steps::Impl>(sys, problem, *this));
}

Zonotope Standard::Steps::initial() const {
    // 1. the initial set, broadcast to the batch of systems
    return impl_->X;
}

double Standard::Steps::time_step() const {
    // 1. the step size of the options
    return impl_->alg.time_step;
}

std::optional<Step<>> Standard::Steps::next() {
    // 1. the state of the steps
    Impl &s = *impl_;
    // 2. the horizon is reached: no step
    if (s.k >= s.steps) {
        return std::nullopt;
    }
    // 3. the step, with the input solution if there is an input set
    const Step<> step = s.in ? s.with_input() : s.without_input();
    // 4. the next call gives the following step
    ++s.k;
    return step;
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// priv_reach_standard_sound - the proven steps of "standard"
//
// The steps are those of priv_batch_step. One system with one set of each kind, in double
// precision on the CPU without a gradient, runs on the lean backend: its tensors are taken over as
// lean tensors and the sets are given back on the backend of the initial set, so it has the same
// bits on every backend. The others run on their own backend. priv_standard_sound_step is the same
// step on host vectors, for the locations of hybrid automata.
//
// Syntax:
//           StandardSoundSteps steps(sys, X0, U, time_step, t_final, zonotope_order);
//           Zonotope R = steps.next();
//
// Inputs:
//           sys - the system
//           X0 - initial set
//           U - input set, none: no input
//           time_step - step size
//           t_final - the horizon
//           zonotope_order - order of the varying input's solution
//
// Outputs:
//           R - the set over the step
//
// See also: priv_reach_standard_sound.h
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's steps are those of priv_reach_standard, not proven
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/Operations/ReachStandardSoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_batch_series.h"
#include "dynamics/linear_sys/private/priv_batch_step.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set for every member of the batch.
Zonotope aux_broadcast(const Zonotope &Z, const Shape &batch) {
    Shape center = batch, generators = batch;
    center.push_back(Z.dim());
    generators.push_back(Z.generators().size(-2));
    generators.push_back(Z.dim());
    return Zonotope(Z.center().broadcast_to(center), Z.generators().broadcast_to(generators));
}

/// The system with its sets for the steps, the input in the state space: B u.
BatchStepSystem aux_system(const LinearSys &sys, const Zonotope &X0,
                           const std::optional<Zonotope> &U) {
    const Tensor &A = sys.A();
    BatchStepSystem S{A, X0.center(), X0.generators(), A.zeros_like({sys.dim()}),
                      A.zeros_like({0, sys.dim()})};
    if (sys.B() && U) {
        const Tensor BT = sys.B()->matrix_transpose();
        S.u0 = U->center().expand_dims(-2).matmul(BT).squeeze(-2);
        S.M = U->generators().matmul(BT);
    }
    return S;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The step ----------------------------------------------------------------------------------------

int64_t priv_standard_sound_count(int zonotope_order, int64_t n) {
    // 1. the box counts for n generators
    return std::max(int64_t(zonotope_order) - 1, int64_t(0)) * n;
}

std::optional<StandardSoundSets> priv_standard_sound_step(const VerifyZonotopeStepper &stepper,
                                                          const VerifyZonoStepCache &L,
                                                          int64_t count, VerifyZonoState &state) {
    // 1. the step, without a budget for the reduction of the input's generators
    std::optional<VerifyZonoStepResult> r = stepper.advance(L, 0.0, state, std::move(state.P));
    // 2. none: the step has no enclosure
    if (!r) {
        return std::nullopt;
    }
    // 3. the set over the step, from the states at both ends, and the set at its end
    StandardSoundSets sets{stepper.interval_set(L, state, *r), std::move(r->stop)};
    // 4. the state that is carried, reduced to the order
    state = std::move(r->state);
    state.P = priv_verify_order_reduce(std::move(state.P), state.b, count);
    // 5. the sets still hold the generators that the step added
    return sets;
}


// The steps ---------------------------------------------------------------------------------------

StandardSoundSteps::StandardSoundSteps(const LinearSys &sys, const Zonotope &X0,
                                       const std::optional<Zonotope> &U, double time_step,
                                       double t_final, int zonotope_order, alg::Curvature curvature)
    : stepper_(aux_system(sys, X0, U), time_step, curvature,
               priv_standard_sound_count(zonotope_order, sys.dim())),
      time_point_(aux_broadcast(X0, stepper_.batch())) {
    // 1. the enclosures of the step size: none, and the step is too large for the series
    if (priv_batch_any(stepper_.failed())) {
        CORA_FAIL(Error::reach_set_explosion,
                  "e^{A dt} has no enclosure for this step size" +
                      priv_batch_members(stepper_.failed()) +
                      ": take a smaller time_step (||A|| time_step is too large for the series)");
    }
    // 2. a Lyapunov weight of A where the errors could grow over the horizon
    stepper_.find_weights(t_final);
    // 3. a step size out of its range
    if (priv_batch_any(stepper_.failed())) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the step has no enclosure: its size is out of the range of the Lyapunov weight" +
                      priv_batch_members(stepper_.failed()) + "; take a smaller time_step");
    }
}

Zonotope StandardSoundSteps::next() {
    // 1. the step
    BatchStepSets sets = stepper_.next();
    // 2. both sets must be finite
    if (const std::string wrong = priv_batch_not_finite(sets); !wrong.empty()) {
        CORA_FAIL(Error::reach_set_explosion, "the state or the bound of its errors overflowed (" +
                                                  wrong + "); take a smaller t_final");
    }
    // 3. the set at its end and the one over it
    time_point_ = std::move(sets.point);
    return std::move(sets.interval);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

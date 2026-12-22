// priv_reach_standard_sound - the steps of "standard" with sound rounding, for one system
//
// Every step is one of priv_verify_zonotope_step with no budget: only the axis-aligned generators
// of the varying input join the box. Then the state is reduced to the order.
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

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps are those of priv_reach_standard, without the rounding errors
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/Operations/ReachStandardSoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The input set, the point 0 without one.
Zonotope aux_input(const LinearSys &sys, const std::optional<Zonotope> &U) {
    if (U) {
        return *U;
    }
    const int64_t m = sys.B() ? sys.B()->shape()[1] : 0;
    return Zonotope(sys.A().zeros_like({m}), sys.A().zeros_like({0, m}));
}

/// Every tensor that the steps read.
std::vector<Tensor> aux_tensors(const LinearSys &sys, const Zonotope &X0,
                                const std::optional<Zonotope> &U) {
    std::vector<Tensor> tensors{sys.A(), X0.center(), X0.generators()};
    if (sys.B()) {
        tensors.push_back(*sys.B());
    }
    if (U) {
        tensors.insert(tensors.end(), {U->center(), U->generators()});
    }
    return tensors;
}

/// Raises if a value of the set is not finite: a bound that overflowed, or a subnormal value, which
/// the proven halving does not represent.
void aux_check_finite(const VerifyZono &Z) {
    auto finite = [](const std::vector<double> &v) {
        return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
    };
    if (!finite(Z.c) || !finite(Z.r) || !std::all_of(Z.G.begin(), Z.G.end(), finite)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "a set of the step is not finite: the bound of its rounding errors overflowed, "
                  "or a state decayed below the normal doubles; shorten the horizon or take "
                  "linear_step = coralean");
    }
}

/// The host zonotope with its box as n generators, on the backend of `like`.
Zonotope aux_zonotope(const VerifyZono &Z, const Tensor &like) {
    const std::size_t n = Z.c.size(), g = Z.G.size();
    std::vector<double> rows;
    rows.reserve((g + n) * n);
    for (const std::vector<double> &gen : Z.G) {
        rows.insert(rows.end(), gen.begin(), gen.end());
    }
    // the box: a diagonal below the generators
    rows.resize((g + n) * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        rows[(g + i) * n + i] = Z.r[i];
    }
    return Zonotope(Tensor::like(like, Z.c, {int64_t(n)}),
                    Tensor::like(like, rows, {int64_t(g + n), int64_t(n)}));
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

void priv_check_standard_sound(const LinearSys &sys, const Zonotope &X0,
                               const std::optional<Zonotope> &U) {
    // 1. one system and one set of each kind
    if (sys.A().ndim() != 2 || X0.center().ndim() != 1 || (sys.B() && sys.B()->ndim() != 2) ||
        (U && U->center().ndim() != 1)) {
        CORA_FAIL(Error::not_supported,
                  "the sound steps of standard take one system and one initial set, not a batch; "
                  "call reach for each of them");
    }
    // 2. every tensor of the problem
    const std::vector<Tensor> tensors = aux_tensors(sys, X0, U);
    // 3. no gradient passes through the steps, and they read doubles on the CPU
    for (const Tensor &t : tensors) {
        // a. a gradient
        if (t.requires_grad()) {
            CORA_FAIL(Error::not_supported,
                      "the sound steps of standard have no gradient; detach the tensors or take "
                      "method = cora");
        }
        // b. single precision or a GPU
        if (!t.holds_host_doubles()) {
            CORA_FAIL(Error::not_supported,
                      "the sound steps of standard compute in double precision on the CPU; convert "
                      "the tensors to float64 on the cpu or take method = cora");
        }
    }
}

StandardSoundSteps::StandardSoundSteps(const LinearSys &sys, const Zonotope &X0,
                                       const std::optional<Zonotope> &U, double time_step,
                                       double t_final, int zonotope_order)
    : stepper_(std::make_unique<VerifyZonotopeStepper>(
          priv_verify_zono_system(sys, X0, aux_input(sys, U)))),
      count_(priv_standard_sound_count(zonotope_order, sys.dim())),
      state_(stepper_->initial_state()), time_point_(X0) {
    // 1. the enclosures of the step size, once
    level_ = stepper_->scales_ok() ? stepper_->level(time_step, true) : nullptr;
    // 2. none: the step is too large for the series of e^{A dt}
    if (level_ == nullptr) {
        CORA_FAIL(Error::reach_set_explosion,
                  "e^{A dt} has no enclosure for this step size; shorten the time step");
    }
    // 3. a Lyapunov weight of A where the errors could grow over the horizon
    priv_verify_attach_weight(*stepper_, t_final);
}

Zonotope StandardSoundSteps::next() {
    // 1. the step
    const std::optional<StandardSoundSets> sets =
        priv_standard_sound_step(*stepper_, *level_, count_, state_);
    // 2. none: the step size is refused
    if (!sets) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the step has no enclosure: its size is out of the range of the Lyapunov "
                  "weight; shorten the time step");
    }
    // 3. both sets must be finite
    aux_check_finite(sets->interval);
    aux_check_finite(sets->point);
    // 4. the set at its end, on the backend of the initial set
    time_point_ = aux_zonotope(sets->point, time_point_.center());
    // 5. the set over it
    return aux_zonotope(sets->interval, time_point_.center());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

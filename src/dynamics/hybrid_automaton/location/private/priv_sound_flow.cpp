// priv_sound_flow - the proven steps of a stay in a location, member by member of a bundle
//
// The windows of a stay from the time 0 to a horizon H: a full step from k dt to (k + 1) dt (the
// times are products, no running sum), and a shorter last step where less than one is left. Every
// member of the start bundle takes the step on its own; the window is the bundle of their sets. A
// linear flow takes the sound zonotope step with every rounding error, a nonlinear one the
// linearization with the error loop in closed form.
//
// Syntax:
//           std::unique_ptr<SoundFlow> flow = priv_sound_linear_flow(A, V, order, curvature, w);
//           std::unique_ptr<SoundFlow> flow = priv_sound_nonlinear_flow(sys, U, alg);
//           priv_sound_stay(*flow, X0, dt, H, on_window);
//
// See also: priv_sound_visit, priv_verify_zonotope_step, priv_lin_reach

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA steps a stay on one grid of the whole run
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/FlowTubeFloat.lean
// CORALean: HybridDynamics/Operations/LinearTubeFloat.lean
// CORALean: HybridDynamics/Operations/NonlinearTubeFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/location/private/priv_sound_flow.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/progress.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/linear_sys/private/priv_growth_weight.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_reach_standard_sound.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The linear flow ---------------------------------------------------------------------------------

/// The generators as the columns of a matrix (n, h), row by row.
HostVec aux_columns(const std::vector<HostVec> &G, std::size_t n) {
    HostVec out(n * G.size());
    for (std::size_t g = 0; g < G.size(); ++g) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i * G.size() + g] = G[g][i];
        }
    }
    return out;
}

/// The identity (n, n).
HostVec aux_identity(int64_t n) {
    HostVec I(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        I[std::size_t(i * n + i)] = 1.0;
    }
    return I;
}

/// x' = A x + v with v in V: the center and the generators of V are the input of the identity.
VerifyZonoSystem aux_system(const Tensor &A, const FloatZono &V) {
    const FloatZono input = priv_float_absorbed(V);
    VerifyZonoSystem S;
    S.A = A;
    S.n = S.k = S.q = A.shape()[0];
    S.x0 = HostVec(std::size_t(S.n), 0.0);
    S.B = S.C = aux_identity(S.n);
    S.uc = input.c;
    S.p = int64_t(input.G.size());
    S.GU = aux_columns(input.G, input.c.size());
    return S;
}

/// The set of a step after the output map C = I, which makes the box n generators; its own box, the
/// rounding of the map, is the error box.
FloatZono aux_zonotope(VerifyZono Z) {
    HostVec lo = priv_float_negated(Z.r);
    return {std::move(Z.c), std::move(Z.G), {std::move(lo), std::move(Z.r)}};
}

/// LinearSys.tubeFloat: one state of the sound step per member.
class LinearFlow : public SoundFlow {
  public:
    LinearFlow(const Tensor &A, const FloatZono &V, int order, alg::Curvature curvature,
               std::optional<GrowthWeight> weight)
        : stepper_(aux_system(A, V), curvature), weight_(std::move(weight)),
          count_(priv_standard_sound_count(order, A.shape()[0])) {
        if (weight_) {
            const LyapunovWeight &w = weight_->weight;
            stepper_.set_weight(w.P, w.L, w.a, weight_->growth);
        }
    }

    void start(const FloatBundle &X0) override {
        // a state without errors per member
        states_.clear();
        for (const FloatZono &Z : X0) {
            const FloatZono Y = priv_float_absorbed(Z);
            states_.push_back(stepper_.state_of(Y.c, aux_columns(Y.G, Y.c.size())));
        }
    }

    FloatWindow step(double h) override {
        // the enclosures of the step size, computed once
        const VerifyZonoStepCache *L = stepper_.scales_ok() ? stepper_.level(h, true) : nullptr;
        FloatWindow w;
        for (VerifyZonoState &state : states_) {
            const std::optional<StandardSoundSets> sets =
                L != nullptr ? priv_standard_sound_step(stepper_, *L, count_, state) : std::nullopt;
            if (!sets) {
                CORA_FAIL(Error::reach_set_explosion,
                          "a step of the location has no enclosure: its size is out of the range "
                          "of the series of e^{A dt} or of the Lyapunov weight; shorten time_step");
            }
            w.set.push_back(aux_zonotope(stepper_.output(sets->interval)));
            w.stop.push_back(aux_zonotope(stepper_.output(sets->point)));
        }
        return w;
    }

    const std::optional<GrowthWeight> &weight() const override { return weight_; }

  private:
    VerifyZonotopeStepper stepper_;
    std::optional<GrowthWeight> weight_;
    int64_t count_;
    std::vector<VerifyZonoState> states_;
};


// The nonlinear flow ------------------------------------------------------------------------------

/// NonlinearSys.FloatHessModel.tubeFloat: per member its set and the error of its last step.
class NonlinearFlow : public SoundFlow {
  public:
    NonlinearFlow(const NonlinearSys &sys, const std::optional<Zonotope> &U,
                  const alg::Linearization &alg, const Tensor &like)
        : sys_(&sys), U_(U), alg_(alg), like_(like) {}

    void start(const FloatBundle &X0) override {
        states_.clear();
        for (const FloatZono &Z : X0) {
            // the operations before a jump leave no error box but a NaN, which the caller refuses
            states_.push_back({library(Z), like_.zeros_like({sys_->dim(), 1})});
        }
    }

    FloatWindow step(double h) override {
        alg::Linearization alg = alg_;
        alg.time_step = h;
        FloatWindow w;
        for (State &state : states_) {
            NonlinearStep s = priv_lin_reach(*sys_, state.set, state.error, U_, alg);
            w.set.push_back(reduced(s.time_interval));
            w.stop.push_back(reduced(s.time_point));
            state = {library(w.stop.back()), std::move(s.error)};
        }
        return w;
    }

    const std::optional<GrowthWeight> &weight() const override { return weight_; }

  private:
    struct State {
        Zonotope set;
        Tensor error;
    };

    /// The set of a step reduced to the order.
    FloatZono reduced(const Zonotope &Z) const {
        return priv_float_reduce(priv_float_from(Z), alg_.zonotope_order);
    }

    /// The zonotope <c, G> of the library.
    Zonotope library(const FloatZono &Z) const {
        const auto n = int64_t(Z.c.size()), h = int64_t(Z.G.size());
        HostVec rows;
        for (const HostVec &g : Z.G) {
            rows.insert(rows.end(), g.begin(), g.end());
        }
        return Zonotope(Tensor::like(like_, Z.c, {n}), Tensor::like(like_, rows, {h, n}));
    }

    const NonlinearSys *sys_;
    std::optional<Zonotope> U_;
    alg::Linearization alg_;
    Tensor like_;
    std::optional<GrowthWeight> weight_; // none
    std::vector<State> states_;
};

/// The share of a step below which a last shorter step is taken: a rest within 2^-30 of a step is a
/// full step.
const double kFullStep = 1.0 - std::ldexp(1.0, -30);

/// The window of the step from a to b = a + dt; a shorter one to H if less than a step is left.
FloatWindow aux_window(SoundFlow &flow, double a, double b, double dt, double H) {
    const double rest = H - a;
    const bool last = rest < kFullStep * dt;
    FloatWindow w = flow.step(last ? rest : dt);
    w.start_time = a;
    w.stop_time = last ? H : b;
    return w;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The flows ---------------------------------------------------------------------------------------

std::unique_ptr<SoundFlow> priv_sound_linear_flow(const Tensor &A, const FloatZono &V, int order,
                                                  alg::Curvature curvature,
                                                  std::optional<GrowthWeight> weight) {
    // 1. the steps of the system with the input set in the state space
    return std::make_unique<LinearFlow>(A, V, order, curvature, std::move(weight));
}

std::unique_ptr<SoundFlow> priv_sound_nonlinear_flow(const NonlinearSys &sys,
                                                     const std::optional<Zonotope> &U,
                                                     const alg::Linearization &alg,
                                                     const Tensor &like) {
    // 1. the steps of the linearization
    return std::make_unique<NonlinearFlow>(sys, U, alg, like);
}


// The stay ----------------------------------------------------------------------------------------

void priv_sound_stay(SoundFlow &flow, const FloatBundle &X0, double dt, double H,
                     const std::function<bool(FloatWindow)> &on_window) {
    // 1. no time left: the start set alone
    if (H <= 0.0) {
        on_window({X0, X0, 0.0, 0.0});
        return;
    }
    // 2. the steps from the start set
    flow.start(X0);
    const std::size_t most = std::size_t(std::ceil(H / dt)) + 2;
    // 3. until the horizon, or a window that is refused
    for (const std::size_t k : progress(most, "steps")) {
        const double a = double(k) * dt;
        if (H <= a || !on_window(aux_window(flow, a, double(k + 1) * dt, dt, H))) {
            return;
        }
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

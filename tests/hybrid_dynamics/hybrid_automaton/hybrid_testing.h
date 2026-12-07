// hybrid_testing - what the tests of simulate and identify share
//
// The bouncing ball, CORA's room heating, and exact runs of the ball.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/hybrid_dynamics/hybrid_automaton/hybrid_automaton.h"
#include "testing.h"

#include <cmath>
#include <vector>

namespace test::hybrid {

using namespace cora;

inline constexpr double kG = 9.81, kBounce = 0.75;

/// The bouncing ball: x' = v, v' = -g above the floor x >= 0, the jump v := -0.75 v at x = 0, v <=
/// 0.
inline HybridAutomaton ball() {
    const Polytope floor(Tensor({{-1.0, 0.0}}), vec({0.0}));
    const Polytope guard(Tensor({{0.0, 1.0}}), vec({0.0}), Tensor({{1.0, 0.0}}), vec({0.0}));
    const LinearReset bounce(Tensor({{1.0, 0.0}, {0.0, -kBounce}}));
    const Location fall("fall", floor, {Transition(guard, bounce, 0)},
                        LinearSys(Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor::zeros({2, 1})),
                        vec({0.0, -kG}));
    return HybridAutomaton("ball", {fall});
}

/// The exact run of the ball from x0 at the times k dt, k = 0..K - 1: (K, 2).
inline std::vector<double> ball_run(double h, double v, double dt, int64_t K) {
    std::vector<double> x;
    double t0 = 0;
    for (int64_t k = 0; k < K; ++k) {
        const double t = double(k) * dt;
        // the bounces before t
        while (true) {
            const double th = (v + std::sqrt(v * v + 2 * kG * h)) / kG;
            if (t0 + th > t) {
                break;
            }
            v = -kBounce * (v - kG * th);
            h = 0;
            t0 += th;
        }
        const double s = t - t0;
        x.push_back(h + v * s - kG / 2 * s * s);
        x.push_back(v - kG * s);
    }
    return x;
}

/// CORA's room heating: two rooms with heaters switched off at 21 and on at 20 (hysteresis), the
/// outside temperature u; four locations (both on, room 1 off, room 2 off, both off).
inline HybridAutomaton room_heating() {
    const double a1 = 0.5, b1 = 0.4, c1 = 6, a2 = 0.5, b2 = 0.3, c2 = 7, off = 21, on = 20;
    const Tensor A({{-(a1 + b1), a1}, {a2, -(a2 + b2)}}), B({{b1}, {b2}});
    const auto plane = [](double e1, double e2, double d) {
        return Polytope(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{e1, e2}}), vec({d}));
    };
    const LinearReset I(Tensor::eye(2));
    // a location of the flow x' = A x + B u + c, its invariant and its switches
    const auto loc = [&](const char *name, const Tensor &inv_a, const std::vector<double> &inv_b,
                         std::vector<Transition> trans, const std::vector<double> &c) {
        return Location(name, Polytope(inv_a, vec(inv_b)), std::move(trans), LinearSys(A, B),
                        vec(c));
    };
    // both heaters on, room 1 off, room 2 off, both off
    return HybridAutomaton(
        "roomHeating",
        {loc("on", Tensor({{1.0, 0.0}, {0.0, 1.0}}), {off, off},
             {Transition(plane(1, 0, off), I, 1), Transition(plane(0, 1, off), I, 2)}, {c1, c2}),
         loc("off1", Tensor({{-1.0, 0.0}, {0.0, 1.0}}), {-on, off},
             {Transition(plane(1, 0, on), I, 0), Transition(plane(0, 1, off), I, 3)}, {0, c2}),
         loc("off2", Tensor({{1.0, 0.0}, {0.0, -1.0}}), {off, -on},
             {Transition(plane(1, 0, off), I, 3), Transition(plane(0, 1, on), I, 0)}, {c1, 0}),
         loc("off", Tensor({{-1.0, 0.0}, {0.0, -1.0}}), {-on, -on},
             {Transition(plane(1, 0, on), I, 2), Transition(plane(0, 1, on), I, 1)}, {0, 0})});
}

} // namespace test::hybrid

// ---------------------------------------  END OF CODE  ---------------------------------------- //

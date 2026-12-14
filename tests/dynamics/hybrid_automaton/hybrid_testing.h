// hybrid_testing - what the tests of simulate and identify share
//
// The bouncing ball, CORA's room heating, and exact runs of the ball.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace test::hybrid {


inline constexpr double kG = 9.81, kBounce = 0.75;

/// The bouncing ball: x' = v, v' = -g above the floor x >= 0, the jump v := -0.75 v at x = 0, v <=
/// 0.
inline cora::dynamics::HybridAutomaton ball() {
    const cora::sets::Polytope floor(cora::Tensor({{-1.0, 0.0}}), vec({0.0}));
    const cora::sets::Polytope guard(cora::Tensor({{0.0, 1.0}}), vec({0.0}),
                                     cora::Tensor({{1.0, 0.0}}), vec({0.0}));
    const cora::dynamics::LinearReset bounce(cora::Tensor({{1.0, 0.0}, {0.0, -kBounce}}));
    const cora::dynamics::Location fall(
        "fall", floor, {cora::dynamics::Transition(guard, bounce, 0)},
        cora::dynamics::LinearSys(cora::Tensor({{0.0, 1.0}, {0.0, 0.0}}),
                                  cora::Tensor::zeros({2, 1})),
        vec({0.0, -kG}));
    return cora::dynamics::HybridAutomaton("ball", {fall});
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
inline cora::dynamics::HybridAutomaton room_heating() {
    const double a1 = 0.5, b1 = 0.4, c1 = 6, a2 = 0.5, b2 = 0.3, c2 = 7, off = 21, on = 20;
    const cora::Tensor A({{-(a1 + b1), a1}, {a2, -(a2 + b2)}}), B({{b1}, {b2}});
    const auto plane = [](double e1, double e2, double d) {
        return cora::sets::Polytope(cora::Tensor::zeros({0, 2}), cora::Tensor::zeros({0}),
                                    cora::Tensor({{e1, e2}}), vec({d}));
    };
    const cora::dynamics::LinearReset I(cora::Tensor::eye(2));
    // a location of the flow x' = A x + B u + c, its invariant and its switches
    const auto loc = [&](const char *name, const cora::Tensor &inv_a,
                         const std::vector<double> &inv_b,
                         std::vector<cora::dynamics::Transition> trans,
                         const std::vector<double> &c) {
        return cora::dynamics::Location(name, cora::sets::Polytope(inv_a, vec(inv_b)),
                                        std::move(trans), cora::dynamics::LinearSys(A, B), vec(c));
    };
    // both heaters on, room 1 off, room 2 off, both off
    return cora::dynamics::HybridAutomaton(
        "roomHeating", {loc("on", cora::Tensor({{1.0, 0.0}, {0.0, 1.0}}), {off, off},
                            {cora::dynamics::Transition(plane(1, 0, off), I, 1),
                             cora::dynamics::Transition(plane(0, 1, off), I, 2)},
                            {c1, c2}),
                        loc("off1", cora::Tensor({{-1.0, 0.0}, {0.0, 1.0}}), {-on, off},
                            {cora::dynamics::Transition(plane(1, 0, on), I, 0),
                             cora::dynamics::Transition(plane(0, 1, off), I, 3)},
                            {0, c2}),
                        loc("off2", cora::Tensor({{1.0, 0.0}, {0.0, -1.0}}), {off, -on},
                            {cora::dynamics::Transition(plane(1, 0, off), I, 3),
                             cora::dynamics::Transition(plane(0, 1, on), I, 0)},
                            {c1, 0}),
                        loc("off", cora::Tensor({{-1.0, 0.0}, {0.0, -1.0}}), {-on, -on},
                            {cora::dynamics::Transition(plane(1, 0, on), I, 2),
                             cora::dynamics::Transition(plane(0, 1, on), I, 1)},
                            {0, 0})});
}

} // namespace test::hybrid

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// flow_testing - exact runs for the property tests of the dynamics
//
// Integrates x' = f(x, t) by the classical Runge-Kutta method with many small steps, on plain
// numbers and so apart from every integrator of the library.
//
// Syntax:
//           std::vector<double> x = test::flow(f, x0, t_end, steps);
//
// Inputs:
//           f - the right-hand side (x, t) -> x'
//           x0 - the start
//           t_end - the time to integrate to
//           steps - the number of steps
//
// Outputs:
//           x - the state at t_end
//
// See also: testing.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: helpers of the tests

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstddef>
#include <vector>

namespace test {

/// The state of x' = f(x, t) at t_end from x0.
template <class F>
std::vector<double> flow(const F &f, std::vector<double> x, double t_end, int steps = 200) {
    const double h = t_end / steps;
    const auto moved = [&](const std::vector<double> &k, double a) {
        std::vector<double> y = x;
        for (std::size_t i = 0; i < y.size(); ++i) {
            y[i] += a * k[i];
        }
        return y;
    };
    for (int s = 0; s < steps; ++s) {
        const double t = h * s;
        const std::vector<double> k1 = f(x, t);
        const std::vector<double> k2 = f(moved(k1, h / 2), t + h / 2);
        const std::vector<double> k3 = f(moved(k2, h / 2), t + h / 2);
        const std::vector<double> k4 = f(moved(k3, h), t + h);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        }
    }
    return x;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //

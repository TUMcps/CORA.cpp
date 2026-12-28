// car_fixtures - the velocity and position of a car in closed form
//
// The reference of the tests of the models of a car: the acceleration a u below the change of the
// location, v^2 linear in the time above it, the speed limit and standstill.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the fixtures of the tests of the models of a car.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/dynamics/road/car_model.h"

#include <algorithm>
#include <cmath>

namespace test {

/// The velocity at the time t from the velocity v0 under the constant input u.
inline double car_velocity(const cora::dynamics::CarParameters &p, double v0, double u, double t) {
    if (!(u > 0)) {
        return std::max(v0 + p.deceleration * u * t, p.stop_speed);
    }
    const double change = p.change_speed, limit = p.limit_speed;
    double v = v0;
    if (v < change) {
        const double reached = (change - v) / (p.acceleration * u);
        if (t <= reached) {
            return v + p.acceleration * u * t;
        }
        v = change;
        t -= reached;
    }
    return std::min(std::sqrt(v * v + 2 * p.fast_acceleration * p.fast_speed * u * t), limit);
}

/// The position at the time t, from s0, by the midpoint rule.
inline double car_position(const cora::dynamics::CarParameters &p, double s0, double v0, double u,
                           double t) {
    constexpr int n = 2000;
    double s = s0;
    for (int k = 0; k < n; ++k) {
        s += car_velocity(p, v0, u, t * (k + 0.5) / n) * t / n;
    }
    return s;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //

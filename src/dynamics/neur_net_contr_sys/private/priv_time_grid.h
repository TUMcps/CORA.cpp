// priv_time_grid - the times of the control periods of a neural network controlled system
//
// The times t0, t0 + h, ..., t1 with a shorter last step if h does not divide t1 - t0, which
// simulate samples at; and the step sizes of the closed loop, whose exact sums are the period and
// the horizon, as the soundness proof of the loop asks: the horizon is cut into floor(t_final / dt)
// whole periods and what is left, and a length L into the differences of the times min(j h, L),
// which are exact doubles.
//
// Syntax:
//           std::vector<double> t = priv_time_grid(t0, t1, h);
//           PeriodSteps s = priv_period_steps(dt, t_final, h);
//
// Inputs:
//           t0 - the start time
//           t1 - the end time
//           h - the step size
//           dt - the control period
//           t_final - the time horizon
//
// Outputs:
//           t - the times t0, t0 + h, ..., t1
//           s - the number of whole periods, the step sizes of one and those of the rest
//
// See also: neur_net_contr_sys.h, reach.cpp, simulate.cpp

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       07-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the two files of CORA that build this grid are one function here
// CORA.cpp: coracpp/neurNetContrSys/time_grid
// CORALean: ContDynamics/Reach/Operations/Periods.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

/// The times t0, t0 + h, ..., t1 with a shorter last step if h does not divide t1 - t0.
inline std::vector<double> priv_time_grid(double t0, double t1, double h) {
    const int steps = priv_num_steps(t1 - t0, h);
    std::vector<double> t;
    t.reserve(std::size_t(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        t.push_back(t0 + i * h);
    }
    t.push_back(t1);
    return t;
}

/// The step sizes of a length, at most about h each, whose exact sum is the length.
inline std::vector<double> priv_exact_steps(double length, double h) {
    int steps = std::max(1, priv_num_steps(length, h));
    // two steps over a length just above 2 h: a third, or the second difference is not exact
    steps += steps == 2 && length > 2 * h ? 1 : 0;
    std::vector<double> sizes;
    sizes.reserve(std::size_t(steps));
    double t = 0;
    for (int j = 1; j <= steps; ++j) {
        const double next = j < steps ? j * h : length;
        sizes.push_back(next - t);
        t = next;
    }
    return sizes;
}

/// The step sizes of the closed loop up to the horizon.
struct PeriodSteps {
    std::int64_t whole;       ///< the number of whole periods
    std::vector<double> step; ///< the step sizes of a whole period
    std::vector<double> rest; ///< those of what is left of the horizon, none if nothing is
};

/// The step sizes of the periods of dt up to t_final, in steps of h.
inline PeriodSteps priv_period_steps(double dt, double t_final, double h) {
    // the remainder is exact, so the whole periods are a whole number up to rounding
    const double rest = std::fmod(t_final, dt);
    return {std::llround((t_final - rest) / dt), priv_exact_steps(dt, h),
            rest > 0 ? priv_exact_steps(rest, h) : std::vector<double>{}};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

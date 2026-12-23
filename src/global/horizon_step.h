// horizon_step - the step size of a reach whose steps reach the time horizon exactly
//
// A reach over [t_start, t_final] takes N = ceil((t_final - t_start) / h - 1e-9) steps of h. Where
// N h is below the horizon in exact arithmetic, the smallest double h' >= h with N h' >= the
// horizon replaces h; else h stays. The slack keeps 0.3 / 0.1 at three steps, the step h' keeps the
// last set over the time horizon.
//
// Syntax:
//           double h = horizon_step(time_step, t_final);
//           double h = horizon_step(time_step, t_final, t_start);
//           const Standard alg = on_horizon(*this, t_final);
//
// Inputs:
//           time_step - the step size h
//           t_final - the time horizon
//           t_start - the start time (default 0)
//
// Outputs:
//           h - time_step, or the double above it whose N steps reach the horizon
//
// See also: exact_time.h
//
// References: none (grid arithmetic)

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB keeps the step, whose K steps may end an ulp before t_final.
// CORA.cpp: coracpp/global/horizon_step

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "global/exact_time.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cora {

/// The step size h' of the steps over [t_start, t_final]: time_step, or, if its N steps end before
/// the horizon, the smallest double with N h' >= t_final - t_start exactly.
inline double horizon_step(double time_step, double t_final, double t_start = 0) {
    // 1. the number of steps; an invalid step or horizon is left to the check of the algorithm
    const double length = t_final - t_start;
    const double count = std::ceil(length / time_step - numerics::kStepCount);
    if (!(time_step > 0 && length > 0 && count >= 1 && count < 2147483647.0)) {
        return time_step;
    }
    // 2. the steps reach the horizon: the step stays
    const auto n = static_cast<std::uint32_t>(count);
    const ExactTime end = ExactTime(t_final) - ExactTime(t_start);
    if (!(ExactTime(time_step).times(n) < end)) {
        return time_step;
    }
    // 3. else the smallest step above it whose n steps do: from the rounded quotient, up, then down
    constexpr double inf = std::numeric_limits<double>::infinity();
    double h = std::max(time_step, length / count);
    while (ExactTime(h).times(n) < end) {
        h = std::nextafter(h, inf);
    }
    while (std::nextafter(h, 0.0) >= time_step &&
           !(ExactTime(std::nextafter(h, 0.0)).times(n) < end)) {
        h = std::nextafter(h, 0.0);
    }
    return h;
}

/// The options of an algorithm with horizon_step in place of time_step (one, or one per location).
template <class Alg>
Alg on_horizon(Alg alg, double t_final, double t_start = 0) {
    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(alg.time_step)>, double>) {
        alg.time_step = horizon_step(alg.time_step, t_final, t_start);
    } else {
        for (double &h : alg.time_step) {
            h = horizon_step(h, t_final, t_start);
        }
    }
    return alg;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

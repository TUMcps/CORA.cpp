// nncs_times_testing - the times of the sets of a closed loop
//
// The oracle runs over step sizes that CORA.cpp computes and returns no times, so the times are
// checked against their definition: in the period p the times p dt + i h before its end, then the
// end, (p + 1) dt and in the last period the horizon, bit for bit.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace test::nncs {

/// The times of a run to t_final in periods of dt and steps of h.
inline std::vector<double> expected_times(double dt, double t_final, double h) {
    const double rest = std::fmod(t_final, dt);
    const long whole = std::lround((t_final - rest) / dt), periods = whole + (rest > 0 ? 1 : 0);
    std::vector<double> times{0.0};
    for (long p = 0; p < periods; ++p) {
        const double length = p < whole ? dt : rest, begin = double(p) * dt;
        for (int i = 1; double(i) * h < length * (1 - 1e-12); ++i) {
            times.push_back(begin + double(i) * h);
        }
        times.push_back(p + 1 < periods ? double(p + 1) * dt : t_final);
    }
    return times;
}

/// The times of a reach set are those of the run.
inline void check_times(const std::string &name, const std::vector<double> &mine, double dt,
                        double t_final, double h) {
    test::check(mine == expected_times(dt, t_final, h), name + ": the times");
}

} // namespace test::nncs

// ---------------------------------------  END OF CODE  ---------------------------------------- //

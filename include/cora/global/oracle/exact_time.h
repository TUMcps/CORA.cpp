// exact_time - lean::exact_time, CORALean's exact time (the `global.exactTime` op of the oracle)
//
// Syntax:
//           lean::ExactTimeAnswer r = lean::exact_time({0.1, 0.2}, {0.25}, 3);
//
// Inputs:
//           a - the doubles that are summed
//           b - the doubles of the second sum
//           k - the multiplier of the sum of a
//
// Outputs:
//           r - the sums as text, the comparison, the roundings of the sum and of the difference
//
// See also: lean/request.h, global/exact_time.h

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// What the oracle computes of two sums of doubles a and b (`Σa`, `Σb`) and a multiplier k.
struct ExactTimeAnswer {
    /// `Σa`, `Σa - Σb` and `k Σa` as ExactTime::text prints them.
    std::string sum, diff, times;
    /// `Σa < Σb` and `Σa <= Σb`.
    bool lt = false, le = false;
    /// The nearest double to `Σa` and to `Σa - Σb`.
    double nearest = 0, diff_nearest = 0;
    /// `rat_up` of `Σa` and of `Σa - Σb`.
    double rat_up = 0, diff_rat_up = 0;
};

/// The exact times of the sums of a and of b and k times the first, as CORALean computes them.
ExactTimeAnswer exact_time(const std::vector<double> &a, const std::vector<double> &b, int64_t k);

/// The pairs of times of U without [t0, t1] (`global.timeSetdiff`, LinearSys.verifyTimeSetdiff),
/// each end as ExactTime::text prints it.
std::vector<std::pair<std::string, std::string>>
time_setdiff(const std::vector<std::pair<double, double>> &U, double t0, double t1);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //

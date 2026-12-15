// signal_testing - what the tests of the logic signals share
//
// Random minimal signals on the grid of halves, the times to compare two signals at (the eighths
// up to 12: every time point, a time inside every piece and the tail), and a brute-force Boolean
// until by its definition for the property tests.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: test helpers

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <vector>

namespace sig_test {

using cora::specification::FourValued;
using cora::specification::Kleene;
using cora::specification::PointSegmentSignal;
using cora::specification::StlInterval;

/// Infinity, the end of an unbounded interval.
inline const double kInf = std::numeric_limits<double>::infinity();

/// Every value of the truth-value type V, in their order.
template <cora::specification::TruthValue V>
std::vector<V> all_values() {
    if constexpr (std::same_as<V, bool>) {
        return {false, true};
    } else if constexpr (std::same_as<V, Kleene>) {
        return {Kleene::false_, Kleene::unknown, Kleene::true_};
    } else {
        return {FourValued::false_, FourValued::unknown, FourValued::inconclusive,
                FourValued::true_};
    }
}

/// The signal of the times and values with the time points dropped that change nothing.
template <cora::specification::TruthValue V>
PointSegmentSignal<V> normalized(const std::vector<double> &times, const std::vector<V> &values) {
    std::vector<double> t;
    std::vector<V> v;
    for (std::size_t i = 0; i < times.size(); ++i) {
        if (i == 0 || values[2 * i] != values[2 * i - 1] || values[2 * i] != values[2 * i + 1]) {
            t.push_back(times[i]);
            v.push_back(values[2 * i]);
            v.push_back(values[2 * i + 1]);
        }
    }
    return PointSegmentSignal<V>(t, v);
}

/// A random signal of at most 5 time points, 0 and then steps of 1/2 to 2.
template <cora::specification::TruthValue V>
PointSegmentSignal<V> random_signal(cora::Rng &rng) {
    const std::vector<V> vals = all_values<V>();
    const std::vector<double> u = rng.uniform(12, 0.0, 1.0);
    const auto n = static_cast<std::size_t>(1 + std::floor(u[0] * 5));
    std::vector<double> times{0.0};
    times.reserve(n);
    for (std::size_t i = 1; i < n; ++i) {
        times.push_back(times.back() + 0.5 * (1 + std::floor(u[i] * 4)));
    }
    std::vector<V> values;
    values.reserve(2 * n);
    const std::vector<double> w = rng.uniform(2 * n, 0.0, 1.0);
    for (std::size_t p = 0; p < 2 * n; ++p) {
        values.push_back(
            vals[static_cast<std::size_t>(std::floor(w[p] * static_cast<double>(vals.size())))]);
    }
    return normalized(times, values);
}

/// A random time interval with bounds on the grid of halves up to 3 and random ends; sometimes a
/// point, sometimes unbounded.
inline StlInterval random_interval(cora::Rng &rng) {
    const std::vector<double> u = rng.uniform(5, 0.0, 1.0);
    const double a = std::floor(u[0] * 5) / 2;
    if (u[1] < 0.1) {
        return StlInterval(a);
    }
    const double b = u[1] < 0.2 ? kInf : a + 0.5 * (1 + std::floor(u[2] * 4));
    return StlInterval(a, b, u[3] < 0.5, std::isfinite(b) && u[4] < 0.5);
}

/// The times 0, 1/8, ..., 12.
inline std::vector<double> times() {
    std::vector<double> out;
    for (int k = 0; k <= 96; ++k) {
        out.push_back(k / 8.0);
    }
    return out;
}

/// Whether the time t is in the interval, by the definition of the ends.
inline bool member(const StlInterval &I, double t) {
    if (I.is_empty_object()) {
        return false;
    }
    return (I.lower() < t || (I.left_closed() && I.lower() == t)) &&
           (t < I.upper() || (I.right_closed() && I.upper() == t));
}

/// The until by its definition at t: some t' with t' - t in I, rhs at t' and lhs strictly between
/// (the witnesses t' on the sixteenths up to 16, enough for signals and intervals on the halves).
inline bool until_at(const PointSegmentSignal<bool> &lhs, const StlInterval &I,
                     const PointSegmentSignal<bool> &rhs, double t) {
    bool held = true; // lhs on (t, t')
    for (double tp = t; tp <= 16; tp += 1.0 / 16) {
        if (tp > t) {
            held = held && lhs.at(tp - 1.0 / 32) && (tp - 1.0 / 16 <= t || lhs.at(tp - 1.0 / 16));
        }
        if (!held) {
            return false;
        }
        if (member(I, tp - t) && rhs.at(tp)) {
            return true;
        }
    }
    return false;
}

/// Whether two signals have the same value at all the sample times.
template <cora::specification::TruthValue V, class F>
bool pointwise(const PointSegmentSignal<V> &s, const F &f) {
    for (const double t : times()) {
        if (s.at(t) != f(t)) {
            return false;
        }
    }
    return true;
}

} // namespace sig_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //

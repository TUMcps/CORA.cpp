// finite_testing - what the tests of the finite signals share
//
// Random finite signals with cell ends on the grid of halves, the times to compare at (the eighths
// up to the duration), a reference value of a cell by its definition, and a check of a signal
// against expected arrays.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: test helpers

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/truth_value.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <vector>

namespace fin_test {

using cora::specification::FiniteSignal;
using cora::specification::Kleene;

/// Every value of V (bool or Kleene), in their order.
template <cora::specification::TruthValue V>
std::vector<V> all_values() {
    if constexpr (std::same_as<V, bool>) {
        return {false, true};
    } else {
        return {Kleene::false_, Kleene::unknown, Kleene::true_};
    }
}

/// A random signal of at most 5 cells of lengths 1/2 to 2, of the duration dur if dur > 0.
template <cora::specification::TruthValue V>
FiniteSignal<V> random_signal(cora::Rng &rng, double dur = 0) {
    const std::vector<V> vals = all_values<V>();
    const std::vector<double> u = rng.uniform(12, 0.0, 1.0);
    const auto n = static_cast<std::size_t>(1 + std::floor(u[0] * 5));
    std::vector<double> t;
    std::vector<V> v;
    double end = 0;
    for (std::size_t i = 0; i < n; ++i) {
        end += 0.5 * (1 + std::floor(u[i + 1] * 4));
        if (dur > 0 && (end >= dur || i + 1 == n)) {
            end = dur;
        }
        // a value other than the one before
        V x =
            vals[static_cast<std::size_t>(std::floor(u[i + 6] * static_cast<double>(vals.size())))];
        if (!v.empty() && x == v.back()) {
            x = vals[(static_cast<std::size_t>(x == vals[0] ? 1 : 0))];
        }
        t.push_back(end);
        v.push_back(x);
        if (end == dur) {
            break;
        }
    }
    return FiniteSignal<V>(t, v);
}

/// The times 0, 1/8, ... up to the duration (and the duration).
inline std::vector<double> times(double dur) {
    std::vector<double> out;
    for (int k = 0; k / 8.0 < dur; ++k) {
        out.push_back(k / 8.0);
    }
    out.push_back(dur);
    return out;
}

/// Whether a signal has these cell ends and values.
template <cora::specification::TruthValue V>
bool is(const FiniteSignal<V> &s, const std::vector<double> &t, const std::vector<V> &v) {
    return s.time() == t && s.value() == v;
}

} // namespace fin_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //

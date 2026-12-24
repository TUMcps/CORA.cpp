// test_lean_signals_until - the until of the point-segment signals against the CORALean oracle
//
// PointSegmentSignal::until against `untilExact`, CORALean's until over the rationals, for Boolean,
// Kleene and four-valued signals: random signals and intervals with times on the halves, the same
// scaled by 0.1, and intervals from 2^-60, whose differences are no doubles. Where every time of
// the oracle's until is a double, the two signals are the same bit for bit; everywhere they have
// the same value at every probed double, among them the times of both and their neighbours.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/signals/@pointSegmentSignal/until.m
// ORACLE: specification/signals/kleeneSignal.m:until
// ORACLE: specification/signals/fourValuedSignal.m:until

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/rng.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "global/exact_rational.h"
#include "oracle_testing.h"
#include "signal_oracle_testing.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using signal_oracle::ask;
using signal_oracle::operand;
using signal_oracle::wire;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The signal with every time point multiplied by f.
template <class V>
PointSegmentSignal<V> aux_scaled(const PointSegmentSignal<V> &s, double f) {
    std::vector<double> t = s.time_points();
    for (double &x : t) {
        x *= f;
    }
    return {t, s.values()};
}

/// The interval with both bounds multiplied by f (not empty).
StlInterval aux_scaled(const StlInterval &I, double f) {
    return {I.lower() * f, I.upper() * f, I.left_closed(), I.right_closed()};
}

/// An exact time m * 2^e of the oracle: the double below it, and whether it is no double.
struct Time {
    double below;
    bool inexact;
};

/// The time of the oracle's text "m*2^e" with m >= 0, a JSON string.
Time aux_time(const Json &text) {
    const std::string t = text.dump();
    ExactInt m;
    std::size_t i = 1;
    for (; t[i] != '*'; ++i) {
        m = m * ExactInt(10) + ExactInt(t[i] - '0');
    }
    const int e = std::stoi(t.substr(t.find('^') + 1));
    // keep 53 bits; a one among the dropped ones makes the time inexact
    const std::int64_t dropped = std::max<std::int64_t>(m.bit_length() - 53, 0);
    const double kept = m.shr(dropped).nearest_bits();
    return {std::ldexp(kept, e + int(dropped)), !m.is_zero() && m.trailing_zeros() < dropped};
}

/// The code of the oracle's signal at the double d: the last of its times up to d decides.
int64_t aux_at(const std::vector<Time> &times, const Json &values, double d) {
    std::size_t k = 0;
    while (k + 1 < times.size() &&
           (times[k + 1].below < d || (times[k + 1].below == d && !times[k + 1].inexact))) {
        ++k;
    }
    const bool point = times[k].below == d && !times[k].inexact;
    return values[2 * k + (point ? 0 : 1)].integer();
}

/// The until of one pair of signals against the oracle's exact one.
template <class V>
void aux_check(const char *op, const PointSegmentSignal<V> &lhs, const StlInterval &I,
               const PointSegmentSignal<V> &rhs) {
    const PointSegmentSignal<V> mine = lhs.until(I, rhs);
    const Json theirs = ask(op,
                            {operand("lhs", wire<V>(lhs)), operand("I", lean::stl_json(I)),
                             operand("rhs", wire<V>(rhs))},
                            "sig");
    std::vector<Time> times;
    std::vector<double> probes = mine.time_points();
    bool exact = true;
    for (std::size_t k = 0; k < theirs["timePoints"].size(); ++k) {
        times.push_back(aux_time(theirs["timePoints"][k]));
        probes.push_back(times.back().below);
        exact = exact && !times.back().inexact;
    }
    if (exact) {
        oracle::check(wire<V>(mine), theirs);
        return;
    }
    // at every time, its neighbours, the middles between them and far out
    std::sort(probes.begin(), probes.end());
    const std::size_t n = probes.size();
    for (std::size_t k = 0; k < n; ++k) {
        const double t = probes[k], next = k + 1 < n ? probes[k + 1] : 2 * t + 1;
        for (const double d : {t, std::nextafter(t, 0.0), std::nextafter(t, 2 * t + 1),
                               t / 2 + next / 2, 2 * t + 1}) {
            test::check(static_cast<int64_t>(mine.at(d)) == aux_at(times, theirs["values"], d),
                        std::string(op) + ": the exact value at a double");
        }
    }
}

/// Random signals and intervals of one truth type, with exact and inexact differences.
template <class V>
void aux_run(const char *op) {
    oracle::run(op, [op](oracle::Random &) {
        Rng rng(3);
        for (int trial = 0; trial < 60; ++trial) {
            const double f = trial % 2 == 0 ? 1.0 : 0.1;
            const auto lhs = aux_scaled(sig_test::random_signal<V>(rng), f);
            const auto rhs = aux_scaled(sig_test::random_signal<V>(rng), f);
            const StlInterval I = aux_scaled(sig_test::random_interval(rng), f);
            aux_check<V>(op, lhs, I, rhs);
            // the same from just above 0
            if (I.upper() > 0.25) {
                const StlInterval J(0x1p-60, I.upper(), I.left_closed(), I.right_closed());
                aux_check<V>(op, lhs, J, rhs);
            }
        }
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    aux_run<bool>("pointSegmentSignal.untilExact");
    aux_run<Kleene>("kleeneSignal.untilExact");
    aux_run<FourValued>("fourValuedSignal.untilExact");
    return test::finish("lean signals until");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

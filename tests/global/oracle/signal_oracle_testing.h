// signal_oracle_testing - the wire form of the logic signals for the tests against the oracle
//
// The oracle reads a truth value as CORA's code, a signal over [0, inf) as its time points and two
// values each, and an interval as CORALean's StlCodec writes it (lean::stl_json). The replies are
// compared with these forms of CORA.cpp's results.
//
// Syntax:
//           cora::Json j = signal_oracle::wire(s);
//           oracle::check("indicator", signal_oracle::wire(s), signal_oracle::ask(op, {...},
//           "sig"));
//
// See also: oracle_testing.h, cora/global/oracle/stl.h

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/oracle/tensor.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "global/exact_rational.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace signal_oracle {

/// The code of a truth value: CORA's, false first and true last.
template <cora::specification::TruthValue V>
int64_t code(V v) {
    return static_cast<int64_t>(v);
}

/// A list of truth values.
template <cora::specification::TruthValue V>
cora::Json wire(const std::vector<V> &values) {
    cora::Json out = cora::Json::array();
    for (const V v : values) {
        out.push(code<V>(v));
    }
    return out;
}

/// A list of times in the oracle's exact text.
inline cora::Json wire_times(const std::vector<double> &times) {
    cora::Json out = cora::Json::array();
    for (const double t : times) {
        out.push(cora::lean::Tensor::encode(t));
    }
    return out;
}

/// A signal over [0, inf): {"timePoints", "values"}.
template <cora::specification::TruthValue V>
cora::Json wire(const cora::specification::PointSegmentSignal<V> &s) {
    cora::Json out = cora::Json::object();
    out.set("timePoints", wire_times(s.time_points()));
    return out.set("values", wire<V>(s.values()));
}

/// A finite signal: {"time", "value"}.
template <cora::specification::TruthValue V>
cora::Json wire(const cora::specification::FiniteSignal<V> &s) {
    cora::Json out = cora::Json::object();
    out.set("time", wire_times(s.time()));
    return out.set("value", wire<V>(s.value()));
}

/// A list of intervals.
inline cora::Json wire(const std::vector<cora::specification::StlInterval> &intervals) {
    cora::Json out = cora::Json::array();
    for (const cora::specification::StlInterval &I : intervals) {
        out.push(cora::lean::stl_json(I));
    }
    return out;
}

/// The member `key` of the request: the wire form `j`.
inline cora::lean::Operand operand(const char *key, cora::Json j) {
    return {key, cora::lean::Wire(std::move(j), "")};
}

/// The member `key` of the reply to `op`.
inline cora::Json ask(const char *op, const std::vector<cora::lean::Operand> &operands,
                      const char *key) {
    return cora::lean::ask(op, operands).get<cora::Json>(key);
}

/// An exact time m * 2^e of the oracle: the double below it, and whether it is no double.
struct Time {
    double below;
    bool inexact;
};

/// The time of the oracle's text "m*2^e" with m >= 0, a JSON string.
inline Time exact_time(const cora::Json &text) {
    const std::string t = text.dump();
    cora::ExactInt m;
    std::size_t i = 1;
    for (; t[i] != '*'; ++i) {
        m = m * cora::ExactInt(10) + cora::ExactInt(t[i] - '0');
    }
    const int e = std::stoi(t.substr(t.find('^') + 1));
    // keep 53 bits; a one among the dropped ones makes the time inexact
    const std::int64_t dropped = std::max<std::int64_t>(m.bit_length() - 53, 0);
    const double kept = m.shr(dropped).nearest_bits();
    return {std::ldexp(kept, e + int(dropped)), !m.is_zero() && m.trailing_zeros() < dropped};
}

/// The code of the oracle's signal at the double d: the last of its times up to d decides.
inline int64_t exact_at(const std::vector<Time> &times, const cora::Json &values, double d) {
    std::size_t k = 0;
    while (k + 1 < times.size() &&
           (times[k + 1].below < d || (times[k + 1].below == d && !times[k + 1].inexact))) {
        ++k;
    }
    const bool point = times[k].below == d && !times[k].inexact;
    return values[2 * k + (point ? 0 : 1)].integer();
}

} // namespace signal_oracle

// ---------------------------------------  END OF CODE  ---------------------------------------- //

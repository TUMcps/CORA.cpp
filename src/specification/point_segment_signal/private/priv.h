// priv - the shared helpers of the point-segment signals
//
// A signal is read as its pieces: piece 2i is the time point t_i, piece 2i+1 the open interval
// after it. Every pointwise operation lays the time points of its operands onto one grid (the
// union of the points, compared exactly), reads each operand's piece on every piece of the grid,
// applies the operation and drops the time points that changed nothing (priv_normalized), so the
// result is minimal again.
//
// Syntax:
//           SignalGrid g = priv_grid(time_points);
//           PointSegmentSignal<V> s = priv_normalized(times, values);
//           PointSegmentSignal<Out> s = priv_combine<Out>(signals, op);
//           PointSegmentSignal<Out> s = priv_map<Out>(a, op);
//           PointSegmentSignal<Out> s = priv_zip<Out>(a, b, op);
//           priv_check_value(v);
//           V c = priv_and(a, b);
//           bool meets = priv_piece_meets(t, p, I);
//
// Inputs:
//           time_points - the time points of each operand
//           times - time points 0 = t_0 < t_1 < ...
//           values - two values per time point, possibly not minimal
//           signals - operands of one value type
//           a - an operand
//           b - an operand of any value type
//           op - the operation on the values at one time
//           v - a value of V
//           t - the time points of a signal
//           p - the index of a piece
//           I - a time interval
//
// Outputs:
//           g - the merged time points, and per operand the index of its piece on each piece
//           s - the minimal signal of the result
//           c - the value of the logic operation
//           meets - whether piece p shares a time with I
//
// See also: point_segment_signal.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the merge of the time points that every pointwise operation of a signal shares

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"

#include <concepts>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cora::specification {

/// The time points of several signals merged, and the piece of each signal on every piece.
struct SignalGrid {
    /// The union of the time points, increasing.
    std::vector<double> times;
    /// pieces[k][p]: the index into the values of operand k of its piece on piece p of the grid.
    std::vector<std::vector<std::size_t>> pieces;
};

/// The merged time points of the operands and the index of each operand's piece on each piece.
SignalGrid priv_grid(const std::vector<const std::vector<double> *> &time_points);

/// The signal of the times and values with the time points dropped that change nothing.
template <TruthValue V>
PointSegmentSignal<V> priv_normalized(const std::vector<double> &times,
                                      const std::vector<V> &values) {
    std::vector<double> t;
    std::vector<V> v;
    for (std::size_t i = 0; i < times.size(); ++i) {
        // a point after the first one is kept where it differs from an interval next to it
        const bool same =
            i > 0 && values[2 * i] == values[2 * i - 1] && values[2 * i] == values[2 * i + 1];
        if (!same) {
            t.push_back(times[i]);
            v.push_back(values[2 * i]);
            v.push_back(values[2 * i + 1]);
        }
    }
    return PointSegmentSignal<V>(std::move(t), std::move(v));
}

/// The signal of op on the values of the signals at every time, op taking a vector of values.
template <TruthValue Out, TruthValue In, class Op>
PointSegmentSignal<Out> priv_combine(const std::vector<PointSegmentSignal<In>> &signals,
                                     const Op &op) {
    std::vector<const std::vector<double> *> times;
    times.reserve(signals.size());
    for (const PointSegmentSignal<In> &s : signals) {
        times.push_back(&s.time_points());
    }
    const SignalGrid grid = priv_grid(times);
    std::vector<Out> values(2 * grid.times.size());
    std::vector<In> at(signals.size());
    // the operation on the values of every operand on each piece
    for (std::size_t p = 0; p < values.size(); ++p) {
        for (std::size_t k = 0; k < signals.size(); ++k) {
            at[k] = signals[k].values()[grid.pieces[k][p]];
        }
        values[p] = op(at);
    }
    return priv_normalized(grid.times, values);
}

/// The signal of op on the value of a at every time.
template <TruthValue Out, TruthValue In, class Op>
PointSegmentSignal<Out> priv_map(const PointSegmentSignal<In> &a, const Op &op) {
    std::vector<Out> values;
    values.reserve(a.values().size());
    for (const In &v : a.values()) {
        values.push_back(op(v));
    }
    return priv_normalized(a.time_points(), values);
}

/// The signal of op on the values of a and b at every time.
template <TruthValue Out, TruthValue A, TruthValue B, class Op>
PointSegmentSignal<Out> priv_zip(const PointSegmentSignal<A> &a, const PointSegmentSignal<B> &b,
                                 const Op &op) {
    const SignalGrid grid = priv_grid({&a.time_points(), &b.time_points()});
    std::vector<Out> values(2 * grid.times.size());
    // the operation on the pieces of both operands
    for (std::size_t p = 0; p < values.size(); ++p) {
        values[p] = op(a.values()[grid.pieces[0][p]], b.values()[grid.pieces[1][p]]);
    }
    return priv_normalized(grid.times, values);
}

/// Raises Error::wrong_value if v is no value of its type (an enum cast from a number).
template <TruthValue V>
void priv_check_value(V v, const std::string &what) {
    if constexpr (!std::same_as<V, bool>) {
        if (!(v <= V::true_)) {
            CORA_FAIL(Error::wrong_value, what + " must be a value of its truth-value type");
        }
    }
}

/// The conjunction of two truth values.
template <TruthValue V>
V priv_and(V a, V b) {
    if constexpr (std::same_as<V, bool>) {
        return a && b;
    } else {
        return and_(a, b);
    }
}

/// The disjunction of two truth values.
template <TruthValue V>
V priv_or(V a, V b) {
    if constexpr (std::same_as<V, bool>) {
        return a || b;
    } else {
        return or_(a, b);
    }
}

/// The negation of a truth value.
template <TruthValue V>
V priv_not(V a) {
    if constexpr (std::same_as<V, bool>) {
        return !a;
    } else {
        return not_(a);
    }
}

/// Whether piece p of a signal with the time points t (the point t_{p/2}, or the open interval
/// after it) shares a time with I.
inline bool priv_piece_meets(const std::vector<double> &t, std::size_t p, const StlInterval &I) {
    const std::size_t k = p / 2;
    if (p % 2 == 0) {
        return !StlInterval(t[k]).and_(I).is_empty_object();
    }
    const double ub = k + 1 < t.size() ? t[k + 1] : std::numeric_limits<double>::infinity();
    return !StlInterval(t[k], ub, false, false).and_(I).is_empty_object();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

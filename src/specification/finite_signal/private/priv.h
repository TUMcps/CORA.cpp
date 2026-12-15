// priv - the shared helpers of the finite signals
//
// priv_finite_combine is the walk of combine through the cells of two signals, for any value type
// of the result (the builder of Kleene signals combines two Boolean ones); priv_finite_normalized
// drops a cell end whose value equals the next one, so a result keeps no two equal neighbours.
//
// Syntax:
//           FiniteSignal<Out> s = priv_finite_combine<Out>(op, lhs, rhs);
//           FiniteSignal<V> s = priv_finite_normalized(time, value);
//
// Inputs:
//           op - the operation on the values of lhs and rhs at one time
//           lhs - a signal
//           rhs - a signal of the same value type
//           time - the ends of the cells
//           value - the value on each cell, neighbours possibly equal
//
// Outputs:
//           s - the signal
//
// See also: finite_signal.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the walk of combine, shared with the builder of Kleene signals

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/finite_signal.h"
#include "cora/specification/truth_value.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace cora::specification {

/// The signal of the cells with a cell end dropped where its value equals the next one.
template <TruthValue V>
FiniteSignal<V> priv_finite_normalized(const std::vector<double> &time,
                                       const std::vector<V> &value) {
    std::vector<double> t;
    std::vector<V> v;
    for (std::size_t i = 0; i < time.size(); ++i) {
        // a cell that the next one continues ends with it
        if (i + 1 == time.size() || value[i] != value[i + 1]) {
            t.push_back(time[i]);
            v.push_back(value[i]);
        }
    }
    return FiniteSignal<V>(std::move(t), std::move(v));
}

/// op on the values of lhs and rhs, cell by cell up to the shorter duration.
template <TruthValue Out, TruthValue In, class Op>
FiniteSignal<Out> priv_finite_combine(const Op &op, const FiniteSignal<In> &lhs,
                                      const FiniteSignal<In> &rhs) {
    const std::vector<double> &lt = lhs.time(), &rt = rhs.time();
    std::vector<double> tim;
    std::vector<Out> val;
    std::size_t i = 0, j = 0;
    // the cell of the result ends where the earlier of the two cells ends
    while (i < lt.size() && j < rt.size()) {
        const double a = lt[i], b = rt[j];
        val.push_back(op(lhs.value()[i], rhs.value()[j]));
        tim.push_back(a <= b ? a : b);
        i += a <= b ? 1 : 0;
        j += a >= b ? 1 : 0;
    }
    return priv_finite_normalized(tim, val);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

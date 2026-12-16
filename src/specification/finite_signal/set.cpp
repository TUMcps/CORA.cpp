// set - a finite signal with a value on a time interval
//
// The result has the value value on [lb, ub), lb = max(lower, 0) and ub = min(upper, duration) of
// the bounds of I (at the duration too if ub is the duration), and the signal's own value
// elsewhere: the cells before lb, a cell end at lb where the value changes there, the new cell up
// to ub where it differs from the cell that contains ub, and the cells after it. An I that leaves
// no time (lb >= ub) is Error::wrong_value.
//
// Syntax:
//           FiniteSignal<V> r = s.set(I, value);
//
// Inputs:
//           I - the time interval (its bounds)
//           value - the value on I
//
// Outputs:
//           r - the signal with the value on I
//
// Guarantee: exact
//
// See also: indicator, at

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@finiteSignal/set.m
// CORALean: Specification/FiniteSignal/Operations/Set.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"
#include "specification/finite_signal/private/priv.h"
#include "specification/point_segment_signal/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of FiniteSignal::set are wrong.
template <TruthValue V>
void aux_check_inputs(const StlInterval &I, double duration, V value) {
    if (!(!I.is_empty_object() && std::max(I.lower(), 0.0) < std::min(I.upper(), duration))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the interval must leave more than one time of the signal"));
    }
    priv_check_value(value, "value");
}


// Steps -------------------------------------------------------------------------------------------

/// The number of cell ends at or before t.
std::size_t aux_count(const std::vector<double> &time, double t) {
    return static_cast<std::size_t>(std::upper_bound(time.begin(), time.end(), t) - time.begin());
}

/// The cells kept before lb and the new cell end at lb: the cell containing lb ends there where its
/// value differs from value, or merges with value if a cell of value ends at lb.
template <TruthValue V>
std::size_t aux_lower(const std::vector<double> &time, const std::vector<V> &v, double lb, V value,
                      std::vector<double> &t, std::vector<V> &w) {
    const std::size_t start = aux_count(time, lb);
    if (v[start] == value || lb <= 0) {
        return start;
    }
    if (start > 0 && time[start - 1] == lb) {
        return v[start - 1] == value ? start - 1 : start;
    }
    t.push_back(lb);
    w.push_back(v[start]);
    return start;
}

/// The cell end at ub with the value before it, unless the cell that contains ub has the value.
template <TruthValue V>
void aux_upper(const std::vector<double> &time, const std::vector<V> &v, double ub, V value,
               std::vector<double> &t, std::vector<V> &w) {
    if (ub == time.back() || v[aux_count(time, ub)] != value) {
        t.push_back(ub);
        w.push_back(value);
    }
}

/// The cells before start, the new cell ends t and values w, and the cells from stop on.
template <TruthValue V>
FiniteSignal<V> aux_spliced(const std::vector<double> &time, const std::vector<V> &v,
                            std::size_t start, std::size_t stop, std::vector<double> t,
                            std::vector<V> w) {
    t.insert(t.begin(), time.begin(), time.begin() + static_cast<std::ptrdiff_t>(start));
    w.insert(w.begin(), v.begin(), v.begin() + static_cast<std::ptrdiff_t>(start));
    t.insert(t.end(), time.begin() + static_cast<std::ptrdiff_t>(stop), time.end());
    w.insert(w.end(), v.begin() + static_cast<std::ptrdiff_t>(stop), v.end());
    return priv_finite_normalized(t, w);
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
FiniteSignal<V> FiniteSignal<V>::set(const StlInterval &I, V value) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I, duration(), value);
    }

    // 1. the bounds cut to the signal
    const double lb = std::max(I.lower(), 0.0), ub = std::min(I.upper(), duration());
    // 2. the new cell ends from lb on: at lb where needed
    std::vector<double> t;
    std::vector<V> w;
    const std::size_t start = aux_lower(time_, value_, lb, value, t, w);
    // 3. at ub, unless the cell there has the value already
    aux_upper(time_, value_, ub, value, t, w);
    // 4. the cells before, the new ones and the cells after ub
    return aux_spliced(time_, value_, start, aux_count(time_, ub), t, w);
}

template FiniteSignal<bool> FiniteSignal<bool>::set(const StlInterval &, bool) const;
template FiniteSignal<Kleene> FiniteSignal<Kleene>::set(const StlInterval &, Kleene) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

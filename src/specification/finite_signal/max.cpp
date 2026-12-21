// max - the largest value of a finite signal on a time interval
//
// The largest of false and the values of the cells [time[i-1], time[i]] that meet the bounds of I,
// the cells taken closed: at a cell end at a bound of I both neighbouring values count. An empty I
// is Error::empty_set.
//
// Syntax:
//           V v = s.max(I);
//
// Inputs:
//           I - the time interval (its bounds)
//
// Outputs:
//           v - the largest value on I (false_ < unknown < true_ for Kleene values)
//
// Guarantee: exact
//
// See also: at, find_intervals

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/max.m
// CORALean: Specification/FiniteSignal/Operations/Max.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/truth_value.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of FiniteSignal::max is wrong.
void aux_check_inputs(const StlInterval &I) {
    if (!(!I.is_empty_object())) {
        CORA_FAIL(Error::empty_set, std::string("the interval must not be empty"));
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The largest value of the cell i and of the cells after it that start at or before ub.
template <TruthValue V>
V aux_largest(const std::vector<double> &time, const std::vector<V> &value, std::size_t i,
              double ub) {
    V val = std::max<V>(false_value<V>(), value[i]);
    for (std::size_t j = i; j + 1 < time.size() && time[j] <= ub; ++j) {
        val = std::max<V>(val, value[j + 1]);
    }
    return val;
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
V FiniteSignal<V>::max(const StlInterval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I);
    }

    // 1. the first cell that ends at or after the lower bound
    const auto i = static_cast<std::size_t>(
        std::lower_bound(time_.begin(), time_.end(), I.lower()) - time_.begin());
    // 2. none: false
    if (i == time_.size()) {
        return false_value<V>();
    }
    // 3. the largest value of it and of the cells after it up to the upper bound
    return aux_largest(time_, value_, i, I.upper());
}

template bool FiniteSignal<bool>::max(const StlInterval &) const;
template Kleene FiniteSignal<Kleene>::max(const StlInterval &) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

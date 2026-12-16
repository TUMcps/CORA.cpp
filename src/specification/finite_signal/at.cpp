// at - the value of a finite signal at a time
//
// The value of the cell [time[i-1], time[i]) that contains t, so at the end of a cell the next
// cell's value; at the duration the last value. A time outside [0, duration] is
// Error::wrong_value.
//
// Syntax:
//           V v = s.at(t);
//
// Inputs:
//           t - a time in [0, duration]
//
// Outputs:
//           v - the value at t
//
// Guarantee: exact
//
// See also: cutoff, max

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/at.m
// CORALean: Specification/FiniteSignal/Operations/At.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/truth_value.h"

#include <algorithm>
#include <cstddef>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of FiniteSignal::at is wrong.
void aux_check_inputs(double t, double duration) {
    if (!(t >= 0 && t <= duration)) {
        CORA_FAIL(Error::wrong_value, std::string("the time must lie in [0, duration]"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
V FiniteSignal<V>::at(double t) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(t, duration());
    }

    // 1. the first cell that ends after t, or the last cell at the duration
    const auto i =
        static_cast<std::size_t>(std::upper_bound(time_.begin(), time_.end(), t) - time_.begin());
    return value_[std::min(i, value_.size() - 1)];
}

template bool FiniteSignal<bool>::at(double) const;
template Kleene FiniteSignal<Kleene>::at(double) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

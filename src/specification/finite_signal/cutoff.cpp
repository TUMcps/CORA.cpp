// cutoff - a finite signal cut at a duration
//
// The signal on [0, dur]: the cells that end before dur, and the cell that contains dur ending
// there. A duration outside [0, duration] is Error::wrong_value.
//
// Syntax:
//           FiniteSignal<V> r = s.cutoff(dur);
//
// Inputs:
//           dur - the new duration, in [0, duration]
//
// Outputs:
//           r - the signal up to dur
//
// Guarantee: exact
//
// See also: at, combine

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/cutoff.m
// CORALean: Specification/FiniteSignal/Operations/Cutoff.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/truth_value.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of FiniteSignal::cutoff is wrong.
void aux_check_inputs(double dur, double duration) {
    if (!(dur >= 0 && dur <= duration)) {
        CORA_FAIL(Error::wrong_value, std::string("the duration must lie in [0, duration]"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
FiniteSignal<V> FiniteSignal<V>::cutoff(double dur) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dur, duration());
    }

    // 1. the first cell that ends at or after dur (the last one if none)
    const auto i = std::min(
        static_cast<std::size_t>(std::lower_bound(time_.begin(), time_.end(), dur) - time_.begin()),
        time_.size() - 1);

    // 2. the cells before it, and it ending at dur
    std::vector<double> t(time_.begin(), time_.begin() + static_cast<std::ptrdiff_t>(i));
    t.push_back(dur);
    return FiniteSignal(
        t, std::vector<V>(value_.begin(), value_.begin() + static_cast<std::ptrdiff_t>(i) + 1));
}

template FiniteSignal<bool> FiniteSignal<bool>::cutoff(double) const;
template FiniteSignal<Kleene> FiniteSignal<Kleene>::cutoff(double) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

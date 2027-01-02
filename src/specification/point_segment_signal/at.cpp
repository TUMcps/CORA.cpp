// at - the value of a point-segment signal at a time
//
// At a time point t_i the value values[2i], between t_i and t_{i+1} the value values[2i+1]. A time
// that is negative or NaN is Error::wrong_value.
//
// Syntax:
//           V v = s.at(t);
//
// Inputs:
//           t - a time, non-negative
//
// Outputs:
//           v - the value of the signal at t
//
// Guarantee: exact
//
// See also: set, find_intervals

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:at
// CORA: specification/signals/fourValuedSignal.m:at
// CORA: specification/signals/@pointSegmentSignal/private/priv_atIdx.m
// CORALean: Specification/PointSegmentSignal/Operations/At.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/truth_value.h"

#include <algorithm>
#include <cstddef>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of PointSegmentSignal::at is wrong.
void aux_check_inputs(double t) {
    if (!(t >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the time must be non-negative"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
V PointSegmentSignal<V>::at(double t) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(t);
    }

    // 1. the last time point at or before t
    const auto k = static_cast<std::size_t>(
        std::upper_bound(time_points_.begin(), time_points_.end(), t) - time_points_.begin() - 1);

    // 2. the value at the point, or on the interval after it
    return time_points_[k] == t ? values_[2 * k] : values_[2 * k + 1];
}

template bool PointSegmentSignal<bool>::at(double) const;
template Kleene PointSegmentSignal<Kleene>::at(double) const;
template FourValued PointSegmentSignal<FourValued>::at(double) const;

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

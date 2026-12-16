// cut_at_first_falling_edge - a Boolean signal made false from its first fall on
//
// The signal keeps its values up to the first piece that is true and followed by a false one, and
// is false from there on; a signal that never falls is returned as it is.
//
// Syntax:
//           PointSegmentSignal<bool> r = s.cut_at_first_falling_edge();
//
// Inputs:
//           s - a Boolean signal
//
// Outputs:
//           r - the signal, false after its first falling edge
//
// Guarantee: exact
//
// See also: find_last, conclusive_interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/cutAtFirstFallingEdge.m
// CORALean: Specification/PointSegmentSignal/Operations/CutAtFirstFallingEdge.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "specification/point_segment_signal/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The first piece that is true with a false one after it (the last piece if there is none).
std::size_t aux_first_fall(const std::vector<bool> &values) {
    std::size_t p = 0;
    while (p + 1 < values.size() && !(values[p] && !values[p + 1])) {
        ++p;
    }
    return p;
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <>
PointSegmentSignal<bool> PointSegmentSignal<bool>::cut_at_first_falling_edge() const {
    // check inputs
    InputChecks checks;

    // 1. the first piece that is true with a false one after it
    std::vector<bool> v = values_;
    const std::size_t p = aux_first_fall(v);
    // 2. false after it, if there is one
    std::fill(v.begin() + static_cast<std::ptrdiff_t>(p) + 1, v.end(), false);
    // 3. the minimal signal of the cut values
    return priv_normalized(time_points_, v);
}


} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

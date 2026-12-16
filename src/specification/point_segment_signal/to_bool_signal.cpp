// to_bool_signal - the Boolean signal of a Kleene signal
//
// True where the Kleene signal is true_, false where it is false_, and map_unknown_to where it is
// unknown: true gives the largest Boolean signal it can be, false the smallest. Without
// map_unknown_to a signal that is unknown at some time is Error::not_defined.
//
// Syntax:
//           PointSegmentSignal<bool> b = s.to_bool_signal();
//           PointSegmentSignal<bool> b = s.to_bool_signal(map_unknown_to);
//
// Inputs:
//           map_unknown_to - the Boolean value of unknown; optional, default: none (no unknown
//             allowed)
//
// Outputs:
//           b - the Boolean signal
//
// Guarantee: exact
//
// See also: from_bool_signal, to_kleene_signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:toBoolSignal
// CORALean: Specification/KleeneSignal/Operations/ToBoolSignal.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "specification/point_segment_signal/private/priv.h"

#include <algorithm>
#include <optional>
#include <string>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

template <>
PointSegmentSignal<bool>
PointSegmentSignal<Kleene>::to_bool_signal(std::optional<bool> map_unknown_to) const {
    // check inputs
    InputChecks checks;

    // 1. without a value for unknown, the signal must never be unknown
    if (!map_unknown_to &&
        std::find(values_.begin(), values_.end(), Kleene::unknown) != values_.end()) {
        CORA_FAIL(Error::not_defined,
                  std::string("the signal is unknown at some time: give map_unknown_to"));
    }
    // 2. true_ and false_ as they are, unknown as given
    const bool unknown = map_unknown_to.value_or(false);
    return priv_map<bool>(
        *this, [unknown](Kleene v) { return v == Kleene::unknown ? unknown : v == Kleene::true_; });
}


} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

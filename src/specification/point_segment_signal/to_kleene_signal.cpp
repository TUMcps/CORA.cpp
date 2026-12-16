// to_kleene_signal - the Kleene signal of a four-valued signal
//
// The Kleene value where the signal is conclusive and map_inconclusive_to where it is
// inconclusive: true_ gives the largest Kleene signal it can be, false_ the smallest. Without
// map_inconclusive_to a signal that is inconclusive at some time is Error::not_defined; a value
// outside Kleene is Error::wrong_value.
//
// Syntax:
//           KleeneSignal k = s.to_kleene_signal();
//           KleeneSignal k = s.to_kleene_signal(map_inconclusive_to);
//
// Inputs:
//           map_inconclusive_to - the Kleene value of inconclusive; optional, default: none (no
//             inconclusive allowed)
//
// Outputs:
//           k - the Kleene signal
//
// Guarantee: exact
//
// See also: from_kleene_signal, to_bool_signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/fourValuedSignal.m:toKleeneSignal
// CORALean: Specification/FourValuedSignal/Operations/ToKleeneSignal.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "specification/point_segment_signal/private/priv.h"

#include <algorithm>
#include <optional>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of PointSegmentSignal::to_kleene_signal is wrong.
void aux_check_inputs(std::optional<Kleene> map_inconclusive_to) {
    if (map_inconclusive_to) {
        priv_check_value(*map_inconclusive_to, "map_inconclusive_to");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <>
PointSegmentSignal<Kleene>
PointSegmentSignal<FourValued>::to_kleene_signal(std::optional<Kleene> map_inconclusive_to) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(map_inconclusive_to);
    }

    // 1. without a value for inconclusive, the signal must never be inconclusive
    if (!map_inconclusive_to &&
        std::find(values_.begin(), values_.end(), FourValued::inconclusive) != values_.end()) {
        CORA_FAIL(Error::not_defined,
                  std::string("the signal is inconclusive at some time: give map_inconclusive_to"));
    }
    // 2. the Kleene values as they are, inconclusive as given
    const Kleene inconclusive = map_inconclusive_to.value_or(Kleene::unknown);
    return priv_map<Kleene>(*this, [inconclusive](FourValued v) {
        return v == FourValued::inconclusive ? inconclusive
               : v == FourValued::true_      ? Kleene::true_
               : v == FourValued::false_     ? Kleene::false_
                                             : Kleene::unknown;
    });
}


} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

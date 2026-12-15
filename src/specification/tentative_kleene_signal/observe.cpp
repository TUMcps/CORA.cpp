// observe - the observations of a Kleene value with one more on a time interval
//
// An observation only adds: true_ marks can_be_true on I, false_ marks can_be_false, unknown marks
// both, so a value that contradicts an earlier one makes the time unknown. A value outside Kleene
// is Error::wrong_value.
//
// Syntax:
//           TentativeKleeneSignal r = s.observe(I, value);
//
// Inputs:
//           I - the times of the observation
//           value - the observed value
//
// Outputs:
//           r - the signal with the observation added
//
// Guarantee: exact
//
// See also: set_invalid, get_interval

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/tentativeKleeneSignal.m:observe
// CORALean: Specification/TentativeKleeneSignal/Operations/Observe.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/stl_interval.h"
#include "cora/specification/tentative_kleene_signal.h"
#include "specification/point_segment_signal/private/priv.h"

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of TentativeKleeneSignal::observe is wrong.
void aux_check_inputs(Kleene value) { priv_check_value(value, "value"); }

} // namespace


// ===========================================  MAIN  =========================================== //

TentativeKleeneSignal TentativeKleeneSignal::observe(const StlInterval &I, Kleene value) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(value);
    }

    // 1. true or unknown: the value can be true on I
    const PointSegmentSignal<bool> t =
        value != Kleene::false_ ? can_be_true_.set(I, true) : can_be_true_;

    // 2. false or unknown: the value can be false on I
    const PointSegmentSignal<bool> f =
        value != Kleene::true_ ? can_be_false_.set(I, true) : can_be_false_;
    return {t, f};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

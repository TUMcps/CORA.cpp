// or_ - the disjunction of signals at every time
//
// The value at a time is the disjunction of the values of the signals there: for Booleans true
// where one is true; for Kleene and four-valued values the disjunction of that logic. The operator
// | calls it for two signals. No signal is Error::wrong_value.
//
// Syntax:
//           PointSegmentSignal<V> s = PointSegmentSignal<V>::or_(signals);
//
// Inputs:
//           signals - the signals, at least one
//
// Outputs:
//           s - the disjunction
//
// Guarantee: exact
//
// See also: and_, not_, combine

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:or_
// CORA: specification/signals/fourValuedSignal.m:or_
// CORALean: Specification/KleeneSignal/Operations/Or.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/truth_value.h"
#include "specification/point_segment_signal/private/priv.h"

#include <string>
#include <vector>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of PointSegmentSignal::or_ is wrong.
template <class Signals>
void aux_check_inputs(const Signals &signals) {
    if (!(!signals.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("there must be a signal"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <TruthValue V>
PointSegmentSignal<V> PointSegmentSignal<V>::or_(const std::vector<PointSegmentSignal> &signals) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(signals);
    }

    // 1. the disjunction of the values of every piece
    return priv_combine<V>(signals, [](const std::vector<V> &v) {
        V c = v[0];
        for (const V &x : v) {
            c = priv_or(c, x);
        }
        return c;
    });
}

template PointSegmentSignal<bool>
PointSegmentSignal<bool>::or_(const std::vector<PointSegmentSignal<bool>> &);
template KleeneSignal KleeneSignal::or_(const std::vector<KleeneSignal> &);
template FourValuedSignal FourValuedSignal::or_(const std::vector<FourValuedSignal> &);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

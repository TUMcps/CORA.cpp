// tentative_kleene_signal - the constructors of the collected observations of a Kleene value
//
//           value(t) = true_ if only can_be_true(t), false_ if only can_be_false(t),
//                      unknown if both, inconclusive if neither
//
// Two Boolean signals say at each time whether the value can be true and whether it can be false.
// empty_signal is the signal before any observation: both false, so inconclusive at every time.
//
// Syntax:
//           TentativeKleeneSignal s(can_be_true, can_be_false);
//           TentativeKleeneSignal s = TentativeKleeneSignal::empty_signal();
//
// Inputs:
//           can_be_true - where the value can be true
//           can_be_false - where the value can be false
//
// Outputs:
//           s - the signal
//
// See also: tentative_kleene_signal.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/tentativeKleeneSignal.m:tentativeKleeneSignal
// CORA: specification/signals/tentativeKleeneSignal.m:emptySignal
// CORALean: Specification/TentativeKleeneSignal/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/tentative_kleene_signal.h"
#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"

#include <utility>

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// the two signals are checked by their constructors
TentativeKleeneSignal::TentativeKleeneSignal(PointSegmentSignal<bool> can_be_true,
                                             PointSegmentSignal<bool> can_be_false)
    : can_be_true_(std::move(can_be_true)), can_be_false_(std::move(can_be_false)) {}

TentativeKleeneSignal TentativeKleeneSignal::empty_signal() {
    // check inputs
    InputChecks checks;

    // 1. nothing can be true or false yet
    const PointSegmentSignal<bool> none = PointSegmentSignal<bool>::uniform_signal(false);
    return {none, none};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

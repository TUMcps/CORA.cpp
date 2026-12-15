// set_possibly_false - marks a time interval at which a property can be false
//
// The signal of where the property can be false becomes its disjunction with the indicator of I
// ([lower, upper), closed at the duration). An empty or one-point I is Error::wrong_value.
//
// Syntax:
//           b.set_possibly_false(I);
//
// Inputs:
//           I - the time interval (its bounds)
//
// Outputs:
//           b - the builder, changed
//
// Guarantee: exact
//
// See also: set_possibly_true, kleene_signal

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/finiteKleeneSignalBuilder.m:setPossiblyFalse
// CORALean: Specification/FiniteKleeneSignalBuilder/Operations/SetPossiblyFalse.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/stl_interval.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of FiniteKleeneSignalBuilder::set_possibly_false is wrong.
void aux_check_inputs(const StlInterval &I) {
    if (!(!I.is_empty_object() && I.lower() < I.upper())) {
        CORA_FAIL(Error::wrong_value, std::string("the interval must have more than one point"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void FiniteKleeneSignalBuilder::set_possibly_false(const StlInterval &I) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I);
    }

    // 1. possibly false also on I
    possibly_false_ =
        possibly_false_ | FiniteSignal<bool>::indicator(possibly_false_.duration(), I, true);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

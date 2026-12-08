// empty - the empty interval, as CORA's stlInterval.empty(n)
//
// Syntax:
//           I = StlInterval::empty();
//           I = StlInterval::empty(n);
//
// Inputs:
//           n - the dimension, 1
//
// Outputs:
//           I - the empty interval
//
// See also: stl_interval.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stlInterval/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl_interval.h"

#include <cstdint>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlInterval::empty are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n == 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("empty: STL intervals are always one-dimensional"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlInterval StlInterval::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the empty interval
    return {};
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

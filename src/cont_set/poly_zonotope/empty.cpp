// empty - the empty polynomial zonotope, as CORA's polyZonotope.empty
//
// CORA's empty set has a center without columns. A polynomial zonotope has no empty member here
// (CORALean: its wrapper OptEmpty holds the empty set), so the call is refused.
//
// Syntax:
//           S = PolyZonotope::empty(n);
//
// Inputs:
//           n - dimension, n >= 0 (default 0 in CORA)
//
// Outputs:
//           S - Error::not_supported
//
// See also: origin

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polyZonotope/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::empty are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "empty: the dimension must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS PolyZonotope PolyZonotope::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. not supported
    return detail::refuse_conversion<PolyZonotope>(
        "PolyZonotope::empty: a polynomial zonotope has no empty member (CORA's zeros(n, 0) "
        "center); use EmptySet");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

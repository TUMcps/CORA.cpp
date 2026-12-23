// fresh_ids - new identifiers for factors that belong to no set yet
//
// A process-wide counter hands out identifiers that no earlier call returned, from any thread.
// Every operation that creates factors without identifiers given by the caller draws from it: the
// conversions of a zonotope or an interval, the fresh factors of restructure, part_zonotope and
// enclose, the factors of linear_combination, and the second set of plus. Two sets built
// independently therefore have no factor in common, and exact_plus, stack and the other operations
// that merge by identifier treat them as independent. Identifiers the caller passes to the
// constructor stay as given: equal identifiers mean the same factor, and the counter counts on
// above them, so a new identifier is never one that a set already has.
//
// Syntax:
//           std::vector<int64_t> id = PolyZonotope::fresh_ids(count);
//
// Inputs:
//           count - the number of identifiers, count >= 0 (Error::wrong_value otherwise)
//
// Outputs:
//           id - count identifiers, consecutive and larger than every identifier drawn before
//
// See also: PolyZonotope, exact_plus, stack

// Authors:       Claude Sonnet 5.5
// Written:       09-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA numbers the factors of every set from 1 (a known problem, #436)
// CORA.cpp: coracpp/polyZonotope/ids

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of PolyZonotope::fresh_ids are wrong.
void aux_check_inputs(int64_t count) {
    if (!(count >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "the number of identifiers must be nonnegative, got " + std::to_string(count));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int64_t> PolyZonotope::fresh_ids(int64_t count) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(count);
    }

    // 1. the identifiers from the counter, consecutive
    return priv_draw_ids(count);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

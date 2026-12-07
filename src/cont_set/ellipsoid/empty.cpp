// empty - the empty ellipsoid of n dimensions
//
// Syntax:
//           Ellipsoid E = Ellipsoid::empty(n);
//
// Inputs:
//           n - dimension, n >= 0
//
// Outputs:
//           E - the ellipsoid with center 0 (n) and Q = 0 (n, n), flagged empty in empty_mask()
//
// See also: Ellipsoid::Ellipsoid, EmptySet::empty

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@ellipsoid/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::empty are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "empty: the dimension must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Ellipsoid Ellipsoid::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the ellipsoid
    Ellipsoid E(Tensor::zeros({n}), Tensor::zeros({n, n}));
    // 2. marked empty
    E.empty_ = EmptyMask::all_members();
    // 3. the empty ellipsoid
    return E;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

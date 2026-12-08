// empty - the empty capsule, and whether a capsule is empty
//
// The empty capsule of dimension n is flagged in empty_mask(); its center and generator are 0 (n)
// and its radius 0.
//
// Syntax:
//           C = Capsule::empty(n);
//           res = C.is_empty();
//
// Inputs:
//           n - the dimension, an integer >= 0
//           C - a capsule of dimension n
//
// Outputs:
//           C - the empty capsule {} of dimension n
//           res - whether the capsule is empty; of a batch, whether every member is
//
// See also: origin, ContSet::empty_mask

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/empty_mask.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::empty are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "empty: the dimension must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Capsule Capsule::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. capsule: all members empty
    return {Unchecked{}, Tensor::zeros({n, 1}), Tensor::zeros({n, 1}), Tensor::zeros({1, 1}),
            EmptyMask::all_members()};
}

bool Capsule::is_empty() const { return empty_.all(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

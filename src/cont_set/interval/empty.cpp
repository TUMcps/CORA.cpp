// empty - the empty interval, as CORA's interval.empty
//
// Syntax:
//           Interval I = Interval::empty(n);
//
// Inputs:
//           n - dimension, n >= 0
//
// Outputs:
//           I - bounds of the shape (n), flagged empty in empty_mask(); is_empty() is true
//
// See also: unbounded, Interval::is_empty

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::empty are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "empty: the dimension must be nonnegative, got " + std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval Interval::empty(int64_t n) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. the bounds keep the dimension; the mask says the set is empty
    const Tensor zero = Tensor::zeros({n});
    // 2. the empty box
    return {zero, zero, 1, EmptyMask::all_members()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

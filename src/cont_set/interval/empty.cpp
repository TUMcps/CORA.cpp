// empty - the empty interval of a given dimension
//
// The bounds have the shape (n) and the interval is flagged empty in empty_mask(), so that
// is_empty() holds and the dimension is kept.
//
// Syntax:
//           I = Interval::empty(n);
//
// Inputs:
//           n - the dimension, n >= 0; a negative n is Error::wrong_value
//
// Outputs:
//           I - the empty interval of dimension n, with bounds (n)
//
// See also: unbounded, Interval::is_empty

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_mask.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>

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
    // 2. the empty interval
    return {zero, zero, 1, EmptyMask::all_members()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

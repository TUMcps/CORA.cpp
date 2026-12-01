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

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Interval Interval::empty(int64_t n) {
    detail::InputChecks checks; // ---
    CORA_CHECK(n >= 0, Error::wrong_value, [&] {
        return "empty: the dimension must be nonnegative, got " + std::to_string(n);
    });
    // end of input checks ---

    // the bounds keep the dimension; the mask says the set is empty
    const Tensor zero = Tensor::zeros({n});
    return {zero, zero, 1, EmptyMask::all_members()};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

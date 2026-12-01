// empty - the empty set of n dimensions, as CORA's emptySet.empty
//
// Syntax:
//           EmptySet E = EmptySet::empty(n);
//
// Inputs:
//           n - dimension, n >= 0 (default 0)
//
// Outputs:
//           E - the empty set of n dimensions
//
// See also: EmptySet::EmptySet, Interval::empty

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::empty(int64_t n) {
    detail::InputChecks checks; // ---
    CORA_CHECK(n >= 0, Error::wrong_value, [&] {
        return "empty: the dimension must be nonnegative, got " + std::to_string(n);
    });
    // end of input checks ---

    return EmptySet(n);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

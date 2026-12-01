// inf - the whole space of n dimensions, as CORA's fullspace.Inf
//
// Syntax:
//           Fullspace F = Fullspace::inf(n);
//
// Inputs:
//           n - dimension, an integer >= 0
//
// Outputs:
//           F - R^n
//
// See also: Interval::unbounded, enclose_points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/Inf.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::inf(int64_t n) {
    detail::InputChecks checks; // ---
    CORA_CHECK(n >= 0, Error::wrong_value,
               [&] { return "inf: the dimension must be nonnegative, got " + std::to_string(n); });
    // end of input checks ---

    return Fullspace(n);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

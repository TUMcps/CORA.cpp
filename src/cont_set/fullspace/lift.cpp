// lift - the whole space in a space of higher dimension, as CORA's fullspace.lift_
//
// CORA does not check dims, CORA.cpp as Interval::lift.
//
// Syntax:
//           Fullspace R = F.lift(N, dims);
//
// Inputs:
//           N - the dimension of the new space, N >= n
//           dims - the position (0-based) of each dimension of F in it
//
// Outputs:
//           R - R^N: the new dimensions are unbounded, as the old ones already are
//
// See also: Interval::lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::lift(int64_t N, const std::vector<int64_t> &dims) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(lift_refusal(N, dims).empty(), Error::wrong_value,
               [&] { return lift_refusal(N, dims); });
    // end of input checks ---

    return Fullspace(N);
}

Set Fullspace::lift_impl(int64_t N, const std::vector<int64_t> &proj) const {
    return lift(N, proj);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

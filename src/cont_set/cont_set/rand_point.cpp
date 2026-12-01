// rand_point - random points of a set, checked, as CORA's contSet.randPoint
//
// Syntax:
//           x = S.rand_point(N, rng);
//
// Inputs:
//           N - number of points, nonnegative
//           rng - the random numbers
//
// Outputs:
//           x - N points of S as columns (..., n, N)
//
// See also: Zonotope::rand_point, Interval::rand_point_impl

// Authors:       Tobias Ladner
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@contSet/randPoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor ContSet::rand_point(int64_t N, Rng &rng) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(N >= 0, Error::wrong_value, [&] {
        return "rand_point: the number of points must be nonnegative, got " + std::to_string(N);
    });
    checks.hand_over();
    // end of input checks ---

    return rand_point_impl(N, rng);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

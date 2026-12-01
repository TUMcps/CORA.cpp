// minus - the polytope shifted by a vector, as CORA's polytope.minus
//
// CORA defines minus for a vector subtrahend only; the Minkowski difference is
// mink_diff. The offsets become b - A v and be - Ae v, the vertices V - v.
//
// Syntax:
//           Pres = P.minus(v);   Pres = P - v;
//
// Inputs:
//           v - a vector (..., n)
//
// Outputs:
//           Pres - {x - v | x in P}
//
// See also: Polytope::plus, Polytope::mink_diff

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// shifting by -v is adding the negated vector: the same numbers as subtracting
Polytope Polytope::minus(const Tensor &v) const {
    detail::InputChecks checks; // ---
    // the checks of plus are off inside this entry
    CORA_CHECK(v.defined() && is_vector(v, dim()), Error::dimension_mismatch, [&] {
        return "minus: the point must be a vector (..., " + std::to_string(dim()) +
               "), got the shape " + (v.defined() ? shape_text(v.shape()) : std::string("()"));
    });
    // end of input checks ---

    return plus(-v);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// box - the smallest box around a polytope, as a polytope, as CORA's polytope.box
//
// A row with an infinite bound is left out; R^n for R^n, the empty set for the empty set. A
// vertex polytope may be a batch, a halfspace polytope may not.
//
// Syntax:
//           Polytope B = P.box();
//
// Inputs:
//           P - polytope
//
// Outputs:
//           B - the polytope of the rows x <= sup and -x <= -inf of the bounds of interval
//
// See also: interval, Polytope::Polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/box.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "global/blocks.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Polytope Polytope::box() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    const int64_t n = dim();
    if (priv_is_fullspace(*this)) return inf(n);
    const Interval I = interval_impl();
    if (I.is_empty()) return empty(n);
    const Tensor eye = identity_block(I.inf().expand_dims(-1), n);
    return Polytope(Tensor::concat({eye, -eye}, -2), Tensor::concat({I.sup(), -I.inf()}, -1));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

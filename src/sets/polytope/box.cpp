// box - the smallest box around a polytope, as a polytope
//
// The result has the rows x <= sup and -x <= -inf of the bounds of the interval hull. A row with an
// infinite bound is left out. R^n gives R^n and the empty set the empty set. A vertex polytope may
// be a batch, a halfspace polytope may not.
//
// Syntax:
//           B = P.box();
//
// Inputs:
//           P - polytope of dimension n
//
// Outputs:
//           B - the box as a polytope of dimension n
//
// See also: interval, Polytope::Polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/box.m
// CORA: contSet/@polytope/private/priv_box_H.m
// CORA: contSet/@polytope/private/priv_box_V.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"
#include "sets/polytope/private/priv.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope Polytope::box() const {
    // check inputs
    InputChecks checks;

    // 1. dimension
    const int64_t n = dim();
    // 2. R^n: R^n
    if (priv_is_fullspace(*this)) {
        return inf(n);
    }
    // 3. the interval enclosure of the set
    const Interval I = interval_impl();
    // 4. empty
    if (I.is_empty()) {
        return empty(n);
    }
    // 5. the unit rows
    const Tensor eye = identity_block(I.inf().expand_dims(-1), n);
    // 6. the bounds as halfspaces
    return Polytope(Tensor::concat({eye, -eye}, -2), Tensor::concat({I.sup(), -I.inf()}, -1));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

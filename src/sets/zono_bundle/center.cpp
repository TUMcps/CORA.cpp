// center - a point of a zonotope bundle near its middle
//
// The center of the constrained zonotope of the bundle, a Chebyshev center of its factors; NaN for
// an empty bundle. Not a batch if the bundle has more than one member. While the
// programs are checked (linprog_checked), the point is proved to lie in every member up to
// rounding.
//
// Syntax:
//           c = bundle.center();
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//
// Outputs:
//           c - a point of the bundle (n)
//
// See also: con_zonotope, ConZonotope::center

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@zonoBundle/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "sets/zono_bundle/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ZonoBundle::center_impl() const {
    // 1. the center of the intersection of the members
    Tensor center = con_zonotope().center();
    // 2. checked: a point of it
    priv_require_in_bundle(*this, center);
    return center;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

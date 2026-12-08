// center - a point of the bundle near its middle, as CORA's zonoBundle.center
//
// The center of the constrained zonotope of the bundle (a Chebyshev center of its factors);
// NaN for an empty bundle. Not a batch if there is more than one member.
//
// Syntax:
//           Tensor c = bundle.center();
//
// Inputs:
//           -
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

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ZonoBundle::center_impl() const { return con_zonotope().center(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

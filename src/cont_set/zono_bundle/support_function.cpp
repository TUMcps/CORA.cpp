// support_function - the support function of a zonotope bundle
//
// The support function of the constrained zonotope of the bundle: a linear program over the factors
// of all members. The empty bundle has -Inf. Not a batch.
//
// Syntax:
//           rho = bundle.support_function(d);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//           d - the direction (n)
//
// Outputs:
//           rho - the maximum of d'x over the bundle, a number ()
//
// See also: con_zonotope, ConZonotope::support_function

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@zonoBundle/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ZonoBundle::support_function_impl(const Tensor &d) const {
    // 1. the support function of the intersection of the members
    return con_zonotope().support_function(d);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

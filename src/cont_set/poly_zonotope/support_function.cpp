// support_function - an upper bound of the support function of a polynomial zonotope
//
// The value for the box method of CORA's supportFunc_ with type upper: d'c plus the sum of the
// absolute values of d' times the generators of the enclosing zonotope.
//
// Syntax:
//           v = pZ.support_function(d);
//
// Inputs:
//           d - direction (n)
//
// Outputs:
//           v - the bound, a number ()
//
// See also: zonotope, interval

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor PolyZonotope::support_function_impl(const Tensor &d) const {
    // 1. via the zonotope
    return zonotope().support_function(d);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

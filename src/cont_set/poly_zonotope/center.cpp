// center - the center of a polynomial zonotope
//
// The center c of the representation, the point of the set where every factor is 0. It is not the
// midpoint of the set.
//
// Syntax:
//           p = pZ.center();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           p - the point c (n)
//
// See also: zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor PolyZonotope::center_impl() const { return c_; }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

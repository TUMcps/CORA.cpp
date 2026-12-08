// is_bounded - whether a polynomial zonotope is bounded
//
// Always true: the factors range over [-1, 1] and the generators are finite.
//
// Syntax:
//           res = pZ.is_bounded();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           res - true
//
// See also: is_full_dim

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool PolyZonotope::is_bounded_impl() const { return true; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

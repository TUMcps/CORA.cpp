// interval - the interval enclosure of a polynomial zonotope
//
// The interval enclosure of the enclosing zonotope (the one that zonotope returns), which bounds
// every factor product by [-1, 1], or by [0, 1] for even exponents. Tighter bounds (splitting the
// factors, branch and bound, Bernstein polynomials) are not available.
//
// Syntax:
//           I = pZ.interval();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           I - an interval of dimension n that contains the set
//
// Guarantee: outer
//
// See also: zonotope

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval PolyZonotope::interval_impl() const { return priv_zonotope(*this).interval(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// interval - the box around a polynomial zonotope, as CORA's polyZonotope.interval
//
// The box of the enclosing zonotope (method "interval"); the bounds of the other methods
// (split, bnb, bernstein) are not ported.
//
// Syntax:
//           I = pZ.interval();
//
// Inputs:
//           -
//
// Outputs:
//           I - the box (n, 1)
//
// See also: zonotope

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval PolyZonotope::interval_impl() const { return zonotope().interval(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

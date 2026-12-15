// convex_hull - an ellipsoid that contains the convex hull of two ellipsoids
//
// The hull of two convex sets contains their union, so the result is the union enclosed by unite
// with method "outer". With an empty second operand the result is the first ellipsoid.
//
// Syntax:
//           Eres = E.convex_hull(S);
//
// Inputs:
//           E - ellipsoid of dimension n
//           S - ellipsoid of dimension n
//
// Outputs:
//           Eres - an ellipsoid that contains the hull
//
// Guarantee: outer
//
// See also: unite, Capsule::convex_hull

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::convex_hull(const Ellipsoid &S) const { return unite(S, "outer"); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

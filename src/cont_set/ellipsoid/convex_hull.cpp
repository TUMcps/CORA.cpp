// convex_hull - an ellipsoid that holds the convex hull of two, as CORA's ellipsoid.convHull_
//
// The union of two convex sets is enclosed by their hull's enclosure: unite in method "outer". CORA
// returns nothing for an empty second operand; here it is the first ellipsoid.
//
// Syntax:
//           Eres = E.convex_hull(S);
//
// Inputs:
//           S - ellipsoid of the same dimension
//
// Outputs:
//           Eres - an ellipsoid that holds the hull
//
// See also: unite, Capsule::convex_hull

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::convex_hull(const Ellipsoid &S) const { return unite(S, "outer"); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

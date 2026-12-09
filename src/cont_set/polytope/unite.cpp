// unite - an enclosure of the union of a polytope and a set
//
// The result is the convex hull of both, the smallest convex set around the union.
//
// Syntax:
//           Pres = P.unite(S);
//           Pres = P.unite(I);
//           Pres = P.unite(p);
//
// Inputs:
//           P - polytope of dimension n
//           S - polytope of dimension n
//           I - interval of dimension n
//           p - point (n)
//
// Outputs:
//           Pres - the convex hull of both, as Polytope::convex_hull
//
// See also: Polytope::convex_hull, Polytope::enclose

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev
// CORA: contSet/@polytope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope Polytope::unite(const Polytope &S) const { return convex_hull(S); }

Polytope Polytope::unite(const Interval &I) const { return convex_hull(I); }

Polytope Polytope::unite(const Tensor &p) const { return convex_hull(p); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

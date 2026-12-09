// plus - the Minkowski sum of two sets of any classes
//
// The function of the pair of classes decides, found in the table of binary_pairs(); a pair that is
// not in it raises Error::noops, sets of different dimension Error::dimension_mismatch. The sum is
// exact for intervals, zonotopes, polytopes, constrained zonotopes and polygons, and an enclosure
// for a capsule, an ellipsoid and the sum of two bundles. The sum with the empty set is empty, with
// the whole space the whole space.
//
//           S = {x + y | x in S1, y in S2}
//
// Syntax:
//           S = plus(S1, S2);
//           S = Set(S1) + Set(S2);
//
// Inputs:
//           S1 - a set of dimension n
//           S2 - a set of dimension n
//
// Outputs:
//           S - the sum, in the class of the operand of lower precedence
//
// See also: registry, Zonotope::plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set plus(const ContSet &S1, const ContSet &S2) { return detail::dispatch(BinaryOp::plus, S1, S2); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

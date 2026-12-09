// conversions - the constructors of a constrained zonotope from another set
//
// Each forwards to the member of the other set that computes the constrained zonotope; a zonotope
// has no constraints, so its center and generators are used as they are.
//
// Syntax:
//           ConZonotope cz(Z);
//           ConZonotope cz(I);
//           ConZonotope cz(P);
//           ConZonotope cz(P, method);
//           ConZonotope cz(P, method, box);
//           ConZonotope cz(bundle);
//
// Inputs:
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//           P - a bounded polytope of dimension n
//           bundle - a zonotope bundle of dimension n
//           method - how the polytope is converted:
//             "exact:supportFunc" (default)   interval enclosure of the set, rows as constraints
//             "exact:vertices"                interval enclosure of the vertices, slack from
//                                             their extremes
//           box - an interval that contains P, used by "exact:supportFunc"; default: the interval
//             enclosure of P
//
// Outputs:
//           cz - the constrained zonotope: the set itself, exact for every conversion
//
// See also: con_zonotope, Polytope::con_zonotope, ZonoBundle::con_zonotope, Interval::zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/conZonotope.m
// CORA: contSet/@zonotope/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"

#include <optional>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ConZonotope::ConZonotope(const Zonotope &Z) : ConZonotope(Z.center(), Z.generators()) {}

ConZonotope::ConZonotope(const Interval &I) : ConZonotope(I.zonotope()) {}

ConZonotope::ConZonotope(const Polytope &P, const std::string &method,
                         const std::optional<Interval> &box)
    : ConZonotope(P.con_zonotope(method, box)) {}

ConZonotope::ConZonotope(const ZonoBundle &bundle) : ConZonotope(bundle.con_zonotope()) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

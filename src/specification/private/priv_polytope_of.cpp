// priv_polytope_of - the set of a specification as a polytope
//
// Syntax:
//           Polytope P = priv_polytope_of(S);
//
// Inputs:
//           S - the set
//
// Outputs:
//           P - the same set as a polytope
//
// See also: priv_polytope_of.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: specification/@specification/check.m
// CORA.cpp only: CORA's polytope constructor dispatches on the class of a contSet

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/private/priv_polytope_of.h"
#include "cora/global/error.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"

#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

using namespace cora::sets;

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// NOLINT(length): one case per class
Polytope priv_polytope_of(const Set &S) {
    // 1. the polytope constructor of the class of the set
    switch (S.class_id()) {
    case ClassId::polytope:
        return S.as<Polytope>();
    case ClassId::interval:
        return Polytope(S.as<Interval>());
    case ClassId::zonotope:
        return Polytope(S.as<Zonotope>());
    case ClassId::con_zonotope:
        return Polytope(S.as<ConZonotope>());
    case ClassId::zono_bundle:
        return Polytope(S.as<ZonoBundle>());
    case ClassId::capsule:
        // the classes of a curved or generated shape
        return Polytope(S.as<Capsule>());
    case ClassId::poly_zonotope:
        return Polytope(S.as<PolyZonotope>());
    case ClassId::empty_set:
        return Polytope(S.as<EmptySet>());
    case ClassId::fullspace:
        return Polytope(S.as<Fullspace>());
    default:
        CORA_FAIL(Error::noops, "no conversion of a " + S.class_name() + " to a polytope");
    }
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //

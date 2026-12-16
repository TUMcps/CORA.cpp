// priv_represents_empty - whether a set is empty, for the classes that have an empty member
//
// See also: priv_represents_empty.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   16-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of representsa for classes with an empty member.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/fullspace/private/priv_represents_empty.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a set of a class with a flag of its own is empty.
bool aux_flagged_empty(const ContSet &S) {
    switch (S.class_id()) {
    case ClassId::interval:
        return static_cast<const Interval &>(S).is_empty();
    case ClassId::ellipsoid:
        return static_cast<const Ellipsoid &>(S).is_empty();
    default:
        return static_cast<const Capsule &>(S).is_empty();
    }
}

/// Whether a set of a class that decides it in representsa is empty.
bool aux_decided_empty(const ContSet &S) {
    switch (S.class_id()) {
    case ClassId::zonotope:
        return static_cast<const Zonotope &>(S).representsa("emptySet", 0.0);
    case ClassId::con_zonotope:
        return static_cast<const ConZonotope &>(S).representsa("emptySet", 0.0);
    case ClassId::zono_bundle:
        return static_cast<const ZonoBundle &>(S).representsa("emptySet", 0.0);
    case ClassId::poly_zonotope:
        return static_cast<const PolyZonotope &>(S).representsa("emptySet", 0.0);
    default:
        return static_cast<const Polytope &>(S).representsa("emptySet", 0.0);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_represents_empty(const ContSet &S) {
    // 1. the classes with a flag of their own
    switch (S.class_id()) {
    case ClassId::empty_set:
        return true;
    case ClassId::interval:
    case ClassId::ellipsoid:
    case ClassId::capsule:
        return aux_flagged_empty(S);
    // 2. the classes that decide it in representsa
    case ClassId::zonotope:
    case ClassId::con_zonotope:
    case ClassId::zono_bundle:
    case ClassId::poly_zonotope:
    case ClassId::polytope:
        return aux_decided_empty(S);
    // 3. the others have no empty member (or no test)
    default:
        return false;
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

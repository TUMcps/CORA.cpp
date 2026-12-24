// is_intersecting - whether a constrained polynomial zonotope may meet another set
//
// The constraint is dropped and the enclosing zonotope of the polynomial part is tested: the answer
// false proves that the sets are disjoint, true says nothing. Against a polytope or an interval
// (the polytope of its bounded sides) row by row (PolyZonotope::is_intersecting). Against a
// zonotope, a constrained zonotope or a zonotope bundle by the linear program of two constrained
// zonotopes; a polynomial zonotope, a constrained polynomial zonotope and a capsule enter it as the
// zonotope of their own polynomial part (a capsule: of its con_poly_zono). CORA answers 'exact'
// questions of these pairs with an error, and contracts the intersection for the last three.
//
// Syntax:
//           bool res = cPZ.is_intersecting(P);
//           bool res = cPZ.is_intersecting(P, tol);
//           bool res = cPZ.is_intersecting(I, tol);
//           bool res = cPZ.is_intersecting(S, tol);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           P - a polytope of dimension n
//           I - an interval of dimension n, not empty
//           S - a set of dimension n: Zonotope, ConZonotope, ZonoBundle, PolyZonotope, ConPolyZono,
//             Capsule, or a polytope or interval; else Error::noops
//           tol - widens the equalities of P, checked and unused by the linear program (optional,
//             default: 0)
//
// Outputs:
//           res - false if the sets are proven disjoint, else true
//
// See also: PolyZonotope::is_intersecting, ConZonotope::is_intersecting

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotope of the polynomial part of a constrained polynomial zonotope, its constraint
/// dropped.
ConZonotope aux_relaxed(const ConPolyZono &S) { return ConZonotope(S.poly_zonotope().zonotope()); }

/// The partner of the linear program: the set as a constrained zonotope that contains it.
ConZonotope aux_partner(const ContSet &S) {
    switch (S.class_id()) {
    case ClassId::zonotope:
        return ConZonotope(static_cast<const Zonotope &>(S));
    case ClassId::con_zonotope:
        return static_cast<const ConZonotope &>(S);
    case ClassId::zono_bundle:
        return static_cast<const ZonoBundle &>(S).con_zonotope();
    case ClassId::poly_zonotope:
        return ConZonotope(static_cast<const PolyZonotope &>(S).zonotope());
    case ClassId::con_poly_zono:
        return aux_relaxed(static_cast<const ConPolyZono &>(S));
    case ClassId::capsule:
        return aux_relaxed(static_cast<const Capsule &>(S).con_poly_zono());
    default:
        CORA_FAIL(Error::noops,
                  "is_intersecting is not implemented for ConPolyZono and " + S.class_name());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ConPolyZono::is_intersecting(const Polytope &P, Tol tol) const {
    // check inputs
    InputChecks checks;

    // 1. without the constraint
    return poly_zonotope().is_intersecting(P, tol);
}

bool ConPolyZono::is_intersecting(const Interval &I, Tol tol) const {
    // check inputs
    InputChecks checks;

    // 1. the interval as a polytope
    return is_intersecting(Polytope(I), tol);
}

bool ConPolyZono::is_intersecting(const ContSet &S, Tol tol) const {
    // check inputs
    InputChecks checks;

    // 1. a polytope row by row
    if (S.class_id() == ClassId::polytope) {
        return is_intersecting(static_cast<const Polytope &>(S), tol);
    }
    // 2. an interval row by row
    if (S.class_id() == ClassId::interval) {
        return is_intersecting(static_cast<const Interval &>(S), tol);
    }
    // 3. every other set by the linear program of two constrained zonotopes
    return aux_relaxed(*this).is_intersecting(aux_partner(S), "exact", tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

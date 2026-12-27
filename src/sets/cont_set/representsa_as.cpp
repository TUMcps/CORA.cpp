// representsa_as - the set as a set of another kind, if it is one
//
// Answers representsa(type, tol) and, if it holds, returns the converted set. The conversion is the
// constructor of the class from this set, through a constrained zonotope where the class has none
// of its own. At tol = 0 the result is this set up to the roundoff of the conversion; with a
// tolerance a set that is only nearly of the kind gives a set that is near it.
//
// Syntax:
//           T = S.representsa_as(type);
//           T = S.representsa_as(type, tol);
//
// Inputs:
//           S - a set of dimension n
//           type - the kind, one that representsa of the class knows:
//             "emptySet"        EmptySet
//             "fullspace"       Fullspace
//             "origin"          the interval [0, 0]
//             "point"           the interval [p, p]
//             "convexSet"       the set itself
//             "interval"        Interval
//             "zonotope"        Zonotope
//             "polytope"        Polytope
//             "conZonotope"     ConZonotope
//             "zonoBundle"      ZonoBundle
//             "polyZonotope"    PolyZonotope
//             "conPolyZono"     ConPolyZono
//             "capsule"         Capsule
//             "ellipsoid"       Ellipsoid
//             "polygon"         Polygon
//             "levelSet"        LevelSet, of an ellipsoid or of the halfspaces of a polytope
//             "parallelotope"   Zonotope
//             "halfspace"       Polytope
//             "hyperplane"      Polytope
//             "conHyperplane"   Polytope
//           tol - the tolerance of representsa; optional
//
// Outputs:
//           T - the set as `type`; none if representsa is false. Error::not_supported if the class
//             of S has no conversion into the kind
//
// See also: representsa

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <concepts>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Conversions -------------------------------------------------------------------------------------

/// Stores the set S of the class A as a T in `out`, if S is of that class and T has a constructor
/// from it, or one from a constrained zonotope that A converts into.
template <class T, class A>
void aux_from(const ContSet &S, std::optional<Set> &out) {
    if (S.class_id() != A::kClassId) {
        return;
    }
    const A &set = static_cast<const A &>(S);
    if constexpr (std::constructible_from<T, const A &>) {
        out = T(set);
    } else if constexpr (std::constructible_from<T, ConZonotope> &&
                         std::constructible_from<ConZonotope, const A &>) {
        out = T(ConZonotope(set));
    }
}

/// The set S as a T; Error::not_supported if its class has no conversion.
template <class T>
Set aux_convert(const ContSet &S) {
    std::optional<Set> out;
    // the class of S is one of these
    aux_from<T, EmptySet>(S, out);
    aux_from<T, Fullspace>(S, out);
    aux_from<T, Polygon>(S, out);
    aux_from<T, LevelSet>(S, out);
    aux_from<T, ConPolyZono>(S, out);
    aux_from<T, Ellipsoid>(S, out);
    aux_from<T, Capsule>(S, out);
    aux_from<T, PolyZonotope>(S, out);
    aux_from<T, Polytope>(S, out);
    aux_from<T, ConZonotope>(S, out);
    aux_from<T, ZonoBundle>(S, out);
    aux_from<T, Zonotope>(S, out);
    aux_from<T, Interval>(S, out);
    if (!out) {
        CORA_FAIL(Error::not_supported, "the conversion from " + S.class_name() + " to " +
                                            class_name(T::kClassId) + " is not supported");
    }
    return *out;
}

/// The empty set of dimension n as a T; Error::not_supported if T has no empty set.
template <class T>
Set aux_empty(int64_t n) {
    if constexpr (requires { T::empty(n); }) {
        return T::empty(n);
    } else {
        CORA_FAIL(Error::not_supported,
                  std::string("a ") + class_name(T::kClassId) + " cannot be the empty set");
    }
}

/// The set S, or the empty set if it is one, as a T.
template <class T>
Set aux_as(const ContSet &S, bool empty) {
    return empty ? aux_empty<T>(S.dim()) : aux_convert<T>(S);
}


// The kinds ---------------------------------------------------------------------------------------

/// The interval [p, p] of the point that S is: the center of its interval enclosure.
Set aux_point(const ContSet &S, bool) {
    const Tensor p = S.interval().center();
    return Interval(p, p);
}

/// The interval [0, 0].
Set aux_origin(const ContSet &S, bool) {
    const Tensor zero = S.interval().inf().zeros_like();
    return Interval(zero, zero);
}

/// The interval that S is.
Set aux_interval(const ContSet &S, bool empty) {
    return empty ? Interval::empty(S.dim()) : S.interval();
}

/// The empty set, the whole space and the set itself.
Set aux_empty_set(const ContSet &S, bool) { return EmptySet(S.dim()); }
Set aux_fullspace(const ContSet &S, bool) { return Fullspace(S.dim()); }
Set aux_itself(const ContSet &S, bool) { return S.uplus(); }

/// The set S as a level set: of an ellipsoid the quadratic one, else that of its halfspaces.
Set aux_level_set(const ContSet &S, bool empty) {
    if (empty || S.class_id() == ClassId::ellipsoid || S.class_id() == ClassId::level_set) {
        return aux_as<LevelSet>(S, empty);
    }
    return aux_convert<Polytope>(S).as<Polytope>().level_set();
}

/// The set S, which represents the kind `type`, in the class of the kind.
Set aux_by_type(const ContSet &S, const std::string &type, bool empty) {
    // the kinds with a class per kind
    static const std::map<std::string, Set (*)(const ContSet &, bool)> classes = {
        {"zonotope", &aux_as<Zonotope>},
        {"parallelotope", &aux_as<Zonotope>},
        {"polytope", &aux_as<Polytope>},
        {"halfspace", &aux_as<Polytope>},
        {"hyperplane", &aux_as<Polytope>},
        {"conHyperplane", &aux_as<Polytope>},
        {"conZonotope", &aux_as<ConZonotope>},
        {"zonoBundle", &aux_as<ZonoBundle>},
        {"polyZonotope", &aux_as<PolyZonotope>},
        {"conPolyZono", &aux_as<ConPolyZono>},
        // the sets with curved sides
        {"capsule", &aux_as<Capsule>},
        {"ellipsoid", &aux_as<Ellipsoid>},
        {"polygon", &aux_as<Polygon>},
        {"levelSet", &aux_level_set},
        {"point", &aux_point},
        {"origin", &aux_origin},
        {"interval", &aux_interval},
        {"emptySet", &aux_empty_set},
        {"fullspace", &aux_fullspace},
        {"convexSet", &aux_itself}};
    // the conversion of the kind
    const auto found = classes.find(type);
    if (found == classes.end()) {
        CORA_FAIL(Error::not_supported, "no conversion into '" + type + "'");
    }
    return found->second(S, empty);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<Set> ContSet::representsa_as(const std::string &type, Tol tol) const {
    // check inputs
    InputChecks checks;

    // 1. the class checks the rest
    checks.hand_over();

    // 2. not of the kind: no set
    if (!representsa_impl(type, tol)) {
        return std::nullopt;
    }
    // 3. the set in the class of the kind, the empty set as its empty one
    return aux_by_type(*this, type, representsa_impl("emptySet", tol));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

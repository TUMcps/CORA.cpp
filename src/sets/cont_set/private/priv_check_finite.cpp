// priv_check_finite - refuses a set whose numbers are not finite, before a test on it answers
//
// A comparison with NaN is false, so a containment or an intersection test on a set with a NaN
// answers something that says nothing about the set. A NaN anywhere in the data of the set is
// Error::reach_set_explosion, and so is an infinite entry of a set of centers and generators. The
// infinite bounds of an interval and the infinite offsets of a polytope are meant, and pass. A
// class without numbers of its own (EmptySet, Fullspace, LevelSet) and a class defined outside
// the library pass as well. The set of a step of a discrete-time system has its own message: its
// time step is part of the system.
//
// Syntax:
//           priv_check_finite(S);
//           priv_check_finite_discrete(S);
//           bool ok = priv_all_finite(t);
//
// Inputs:
//           S - a set of any class
//           t - a tensor
//
// Outputs:
//           ok - whether every entry of t is finite
//
// See also: priv_check_finite.h

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's checks answer on a set with NaN

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_check_finite.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/tensor/private/priv_entries_finite.h"

#include <algorithm>
#include <initializer_list>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether no entry of t is NaN; infinite ones are allowed.
bool aux_no_nan(const Tensor &t) {
    return priv_all_finite(t) || t.detach().isnan().sum().item() == 0.0;
}

/// Whether every entry of every one of the tensors is finite.
bool aux_all_finite(std::initializer_list<Tensor> parts) {
    return priv_entries_finite({parts.begin(), parts.size()});
}

/// Whether no entry of any of the tensors is NaN.
bool aux_none_nan(std::initializer_list<Tensor> parts) {
    return std::all_of(parts.begin(), parts.end(), aux_no_nan);
}

/// Whether the polytope has no NaN in its rows and offsets, or in its vertices.
bool aux_polytope(const Polytope &P) {
    return P.is_h_rep() ? aux_none_nan({P.A(), P.b(), P.Ae(), P.be()}) : aux_no_nan(P.V());
}

/// Whether the center and the generators of the zonotope are finite.
bool aux_zonotope(const Zonotope &Z) { return aux_all_finite({Z.center(), Z.generators()}); }

/// Whether the numbers of the set of class S can be compared.
bool aux_comparable(const ContSet &S) {
    switch (S.class_id()) {
    // centers and generators: finite
    case ClassId::zonotope:
        return aux_zonotope(static_cast<const Zonotope &>(S));
    case ClassId::zono_bundle: {
        const auto &parts = static_cast<const ZonoBundle &>(S).zonotopes();
        return std::all_of(parts.begin(), parts.end(), aux_zonotope);
    }
    case ClassId::poly_zonotope: {
        const auto &P = static_cast<const PolyZonotope &>(S);
        return aux_all_finite({P.center(), P.generators(), P.independent_generators()});
    }
    case ClassId::con_zonotope: {
        const auto &Z = static_cast<const ConZonotope &>(S);
        return aux_all_finite({Z.c(), Z.generators(), Z.A(), Z.b()});
    }
    case ClassId::con_poly_zono: {
        const auto &P = static_cast<const ConPolyZono &>(S);
        return aux_all_finite({P.c(), P.generators(), P.independent_generators(), P.A(), P.b()});
    }
    // the matrices of an inequality
    case ClassId::spectra_shadow: {
        const auto &P = static_cast<const SpectraShadow &>(S);
        return aux_all_finite({P.A(), P.c(), P.generators()});
    }
    case ClassId::capsule: {
        const auto &C = static_cast<const Capsule &>(S);
        return aux_all_finite({C.c(), C.generator(), C.r()});
    }
    case ClassId::ellipsoid: {
        const auto &E = static_cast<const Ellipsoid &>(S);
        return aux_all_finite({E.q(), E.Q()});
    }
    // bounds and offsets: infinite ones are meant
    case ClassId::interval: {
        const auto &I = static_cast<const Interval &>(S);
        return aux_none_nan({I.inf(), I.sup()});
    }
    case ClassId::polytope:
        return aux_polytope(static_cast<const Polytope &>(S));
    case ClassId::polygon: {
        const auto &pieces = static_cast<const Polygon &>(S).pieces();
        return std::all_of(pieces.begin(), pieces.end(), aux_polytope);
    }
    // no numbers of its own, or not known
    default:
        return true;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_all_finite(const Tensor &t) {
    // 1. every entry, read in place on the CPU
    return priv_entries_finite({&t, 1});
}

void priv_check_finite(const ContSet &S) {
    // 1. a set without an answer is refused: it is neither inside nor outside another
    if (!aux_comparable(S)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the " + S.class_name() +
                      " has NaN or infinite entries, so no test on it has an answer; if it is a "
                      "reachable set, lower the time_step or t_final, or use another algorithm");
    }
}

void priv_check_finite_discrete(const ContSet &S) {
    // 1. the numbers of the set overflowed: it encloses nothing
    if (!aux_comparable(S)) {
        CORA_FAIL(Error::reach_set_explosion,
                  "the " + S.class_name() +
                      " of a step has NaN or infinite entries: the reachable set of the "
                      "discrete-time system overflows; lower t_final or start from a smaller set");
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

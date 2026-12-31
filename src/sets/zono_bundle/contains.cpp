// contains - whether a zonotope bundle contains points, a zonotope, an interval or a bundle
//
// A point is inside if every member holds it, each point has a flag of its own. A zonotope or an
// interval is inside if every member holds it, a bundle if every member holds it by its facets,
// which is decided on the constrained zonotope of the other bundle. The empty interval is in every
// set. Not a batch.
//
// Syntax:
//           mask = bundle.contains(p);
//           mask = bundle.contains(p, method);
//           mask = bundle.contains(p, method, tol);
//           res = bundle.contains(Z, method, tol);
//           res = bundle.contains(I, method, tol);
//           res = bundle.contains(S, method, tol);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//           p - points (..., N, n), or one point (n)
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//           S - a zonotope bundle of dimension n
//           method - how containment is decided; optional, default "exact"; any string that
//             cora::choices("ZonoBundle.contains", "method") lists, with what each is good for: the
//             tests of the library and own ones (cora::help("register")). "approx" is for points;
//             a string that is not listed is Error::no_specific_alg
//           tol - how far a point or set may lie outside the bundle (the intersection), max norm;
//             "exact:polytope" moves its halfspaces (Polytope::contains); optional, default: the
//             repository tolerance (docs/architecture.md)
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n)
//           res - whether the set lies in the bundle
//
// See also: is_intersecting, Zonotope::contains, ConZonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonoBundle/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/methods.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zono_bundle/private/priv.h"

#include <string>
#include <variant>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the call is refused: a batch, a method that is unknown, needs Polytope, or is
/// not supported for a set.
void aux_check_inputs(const ZonoBundle &bundle, const std::string &method, bool points) {
    priv_check_batch((bundle.zonotopes().front()).center().expand_dims(-1));
    if (!methods::zono_bundle_contains().has(method)) {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for this set");
    }
    if (method == "approx" && !points) {
        CORA_FAIL(Error::not_supported,
                  std::string("the method 'approx' is not supported for a set; "
                              "use 'exact'"));
    }
}

/// Raises if the points are refused: not (..., n).
void aux_check_points(const ZonoBundle &bundle, const Tensor &p) {
    if (is_vector(p, bundle.dim())) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch,
              "the points must be (..., " + std::to_string(bundle.dim()) +
                  "), one per row, got the shape " + shape_text(p.shape()));
}


// Members -----------------------------------------------------------------------------------------

/// The tolerance of the bundle: a default one of the size of its first member.
double aux_tolerance(const std::vector<Zonotope> &Z, const Tol &tol_arg) {
    const Zonotope &first = Z.front();
    return tol_of_data(resolve_tol(tol_arg, first.center().dtype()), tol_arg,
                       {first.center(), first.generators()});
}

/// Whether every member contains the set S (by the member's own exact test).
template <class S>
bool aux_all_members(const ZonoBundle &bundle, const S &set, double tol) {
    // at a distance: every member at rounding, else the corners against the intersection
    const bool distance = distance_beyond_rounding(tol) > 0;
    // badly scaled, the rounded test of a member can hold what lies outside: the exact one
    const Zonotope &first = bundle.zonotopes().front();
    const double member =
        distance ? default_tol(first.center().dtype())
                 : (linprog_badly_scaled({first.center(), first.generators()}) ? 0.0 : tol);
    bool all = true;
    for (const Zonotope &Z : bundle.zonotopes()) {
        all = all && Z.contains(set, "exact", member);
    }
    if (all || !distance) {
        return all;
    }
    return bundle.con_zonotope().contains(set, "exact", tol);
}

/// The flags of the points p (..., n) against every member: 1 where all members contain the point.
Mask aux_members_points(const ZonoBundle &bundle, const Tensor &p, double tol) {
    Shape batch = p.shape();
    batch.pop_back();
    Tensor flags = p.full_like(batch, 1.0);
    for (const Zonotope &Z : bundle.zonotopes()) {
        flags = flags.minimum(Z.contains(p, "exact", tol).tensor());
    }
    return Mask(flags);
}


// Sets --------------------------------------------------------------------------------------------

/// Whether the bundle contains the interval I.
bool aux_interval(const ZonoBundle &bundle, const Interval &I, bool polytope, double tol) {
    // the empty interval is in every set
    if (I.is_empty()) {
        return true;
    }
    // the polytope of the bundle decides, else every member contains the interval
    return polytope ? bundle.polytope().contains(I, "exact", tol) : aux_all_members(bundle, I, tol);
}


// Scale -------------------------------------------------------------------------------------------

/// Raises for data beyond 2^40 or below 2^-40: the facets and programs of the test can then call a
/// bundle contained that is not.
void aux_check_scale(const std::vector<Zonotope> &outer, const std::vector<Zonotope> &inner) {
    for (const std::vector<Zonotope> *list : {&outer, &inner}) {
        for (const Zonotope &Z : *list) {
            if (linprog_badly_scaled({Z.center(), Z.generators()})) {
                CORA_FAIL(Error::not_supported,
                          std::string("whether the bundle contains the other one cannot be "
                                      "decided for entries beyond 2^40 or below 2^-40"));
            }
        }
    }
}


/// Whether the bundle contains the bundle S.
bool aux_bundle(const ZonoBundle &bundle, const ZonoBundle &S, bool polytope, double tol) {
    // the polytope of the bundle decides
    if (polytope) {
        return bundle.polytope().contains(S, "exact", tol);
    }
    // the other bundle as one constrained zonotope
    const ConZonotope inner = S.con_zonotope();
    // every member must contain it
    for (const Zonotope &Z : bundle.zonotopes()) {
        if (!priv_con_zonotope_in_zonotope(inner, Z, rounding_share(tol))) {
            // at a distance beyond rounding: the vertices of S as points of the intersection
            return distance_beyond_rounding(tol) > 0 &&
                   bundle.con_zonotope().contains(S.vertices(), "exact", tol).all();
        }
    }
    // contained, as far as the scale of the data lets the test say so
    aux_check_scale(bundle.zonotopes(), S.zonotopes());
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::contains are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const Tensor &p, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype());
    aux_check_points(self, p);
    aux_check_inputs(self, method, true);
}

/// Raises if the inputs of ZonoBundle::contains are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const Zonotope &S, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype());
    priv_check_operand(self, S.dim(), S.center().expand_dims(-1), "contains");
    aux_check_inputs(self, method, false);
}

/// Raises if the inputs of ZonoBundle::contains are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const Interval &I, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype());
    priv_check_operand(self, I.dim(), I.inf().expand_dims(-1), "contains");
    aux_check_inputs(self, method, false);
}

/// Raises if the inputs of ZonoBundle::contains are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const ZonoBundle &S, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype());
    priv_check_operand(self, S.dim(), (S.zonotopes().front()).center().expand_dims(-1), "contains");
    aux_check_inputs(self, method, false);
    priv_check_batch((S.zonotopes().front()).center().expand_dims(-1));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask priv_contains_by(const ZonoBundle &bundle, const methods::BundleOperand &S, bool polytope,
                      bool members, double tol) {
    // check inputs
    InputChecks checks;

    // 1. the backend of the flag of a set, from the first member
    const Tensor &like = bundle.zonotopes().front().center();
    // 2. points: each member, the polytope or the intersection
    if (const Tensor *const *p = std::get_if<const Tensor *>(&S)) {
        if (members && distance_beyond_rounding(tol) == 0) {
            return aux_members_points(bundle, **p, tol);
        }
        return polytope ? bundle.polytope().contains(**p, "exact", tol)
                        : bundle.con_zonotope().contains(**p, "exact", tol);
    }
    // 3. a zonotope
    if (const Zonotope *const *other = std::get_if<const Zonotope *>(&S)) {
        return {polytope ? bundle.polytope().contains(**other, "exact", tol)
                         : aux_all_members(bundle, **other, tol),
                like};
    }
    // 4. an interval
    if (const Interval *const *I = std::get_if<const Interval *>(&S)) {
        return {aux_interval(bundle, **I, polytope, tol), like};
    }
    // 5. a bundle
    return {aux_bundle(bundle, *std::get<const ZonoBundle *>(S), polytope, tol), like};
}


// Points ------------------------------------------------------------------------------------------

Mask ZonoBundle::contains(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, p, method);
    }

    // 1. the tolerance
    const double tol = aux_tolerance(Z_, tol_arg);

    // 2. by the method of that name, of the library or an own one
    return methods::zono_bundle_contains().call(method, *this, &p, tol);
}


// Sets --------------------------------------------------------------------------------------------

bool ZonoBundle::contains(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, S, method);
    }

    // 1. the tolerance
    const double tol = aux_tolerance(Z_, tol_arg);

    // 2. by the method of that name, of the library or an own one
    return methods::zono_bundle_contains().call(method, *this, &S, tol);
}

bool ZonoBundle::contains(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, I, method);
    }

    // 1. the tolerance
    const double tol = aux_tolerance(Z_, tol_arg);

    // 2. by the method of that name, of the library or an own one
    return methods::zono_bundle_contains().call(method, *this, &I, tol);
}

bool ZonoBundle::contains(const ZonoBundle &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, S, method);
    }

    // 1. the tolerance
    const double tol = aux_tolerance(Z_, tol_arg);

    // 2. by the method of that name, of the library or an own one
    return methods::zono_bundle_contains().call(method, *this, &S, tol);
}

Mask ZonoBundle::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

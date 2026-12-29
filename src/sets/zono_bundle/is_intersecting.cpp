// is_intersecting - whether a zonotope bundle and a set or points intersect
//
// "exact" is false only where it is proved in exact arithmetic that the members of the bundle and
// the other set share no point (a linear program with a checked certificate); "approx" tests the
// interval enclosures of the two sets, so it can say true for disjoint sets. Points are tested by
// contains, whatever the method, a flag per point. The empty interval meets nothing. Not a batch.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           res = bundle.is_intersecting(S);
//           res = bundle.is_intersecting(S, method);
//           res = bundle.is_intersecting(S, method, tol);
//           res = bundle.is_intersecting(Z, method, tol);
//           res = bundle.is_intersecting(I, method, tol);
//           mask = bundle.is_intersecting(p, method, tol);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//           S - a zonotope bundle of dimension n
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//           p - points (..., n), one per row
//           method - how the intersection is decided (optional):
//             "exact" (default)   not proved disjoint, by a linear program
//             "approx"            the interval enclosures only; for points as "exact"
//           tol - for points the tolerance of contains, for "approx" how far the interval enclosure
//             of the set is enlarged; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           res - whether the sets intersect
//           mask - for points, one flag per point (...): whether it lies in the bundle
//
// See also: contains, intersect, Interval::is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zono_bundle/private/priv.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Methods -----------------------------------------------------------------------------------------

/// Why the method is refused, if it is, or the call is for a batch (this bundle or the other set,
/// whose tensors are like `other`).
void aux_check_inputs(const ZonoBundle &bundle, const Tensor &other, const std::string &method) {
    if (method != "exact" && method != "approx") {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'exact' or 'approx', got '" + method + "'");
    }
    priv_check_batch((bundle.zonotopes().front()).center().expand_dims(-1));
    priv_check_batch(other);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::is_intersecting are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const ZonoBundle &S, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype());
    // the operand's first member is the shape to compare with
    const Tensor other = (S.zonotopes().front()).center().expand_dims(-1);
    priv_check_operand(self, S.dim(), other, "is_intersecting");
    aux_check_inputs(self, other, method);
}

/// Raises if the inputs of ZonoBundle::is_intersecting are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z_,
                      const Zonotope &Z, const std::string &method) {
    check_tol(tol_arg, Z_.front().center().dtype());
    priv_check_operand(self, Z.dim(), Z.center().expand_dims(-1), "is_intersecting");
    aux_check_inputs(self, Z.center().expand_dims(-1), method);
}

/// Raises if the inputs of ZonoBundle::is_intersecting are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const Interval &I, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype());
    priv_check_operand(self, I.dim(), I.inf().expand_dims(-1), "is_intersecting");
    aux_check_inputs(self, I.inf().expand_dims(-1), method);
}


/// Whether the bundle holds the points p; badly scaled, by the bundle as one constrained zonotope,
/// which tells "not proved" from "apart".
Mask aux_meets_points(const ZonoBundle &bundle, const Tensor &p, const Tol &tol) {
    const Zonotope &first = bundle.zonotopes().front();
    if (linprog_badly_scaled({first.center(), first.generators(), p})) {
        return bundle.con_zonotope().is_intersecting(p, "exact", tol);
    }
    return bundle.contains(p, "exact", tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ZonoBundle::is_intersecting(const ZonoBundle &S, const std::string &method,
                                 Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, S, method);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Z_.front().center().dtype(), *this, S);

    // 2. the interval enclosures
    if (method == "approx") {
        return interval().is_intersecting(S.interval(), tol).all();
    }
    // 3. else the bundle of both is not proved empty
    return !priv_bundle_proved_disjoint(intersect(S));
}

bool ZonoBundle::is_intersecting(const Zonotope &Z, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, Z, method);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Z_.front().center().dtype(), *this, Z);

    // 2. the interval enclosures, or the emptiness of the bundle of both
    if (method == "approx") {
        return interval().is_intersecting(Z.interval(), tol).all();
    }
    // 3. else the bundle of both is not proved empty
    return !priv_bundle_proved_disjoint(intersect(Z));
}

bool ZonoBundle::is_intersecting(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, I, method);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Z_.front().center().dtype(), *this, I);

    // 2. the interval enclosure and the interval
    if (method == "approx") {
        return interval().is_intersecting(I, tol).all();
    }
    // 3. the empty interval meets nothing; else as for a zonotope
    return !I.is_empty() && !priv_bundle_proved_disjoint(intersect(I));
}

Mask ZonoBundle::is_intersecting(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z_.front().center().expand_dims(-1), method);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_points(p);
    // 2. the points are tested with contains, whatever the method
    return aux_meets_points(*this, p, tol_arg);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// is_intersecting - whether a zonotope bundle and a set or points intersect
//
// "exact" asks whether the bundle of both is empty (a linear program on its constrained
// zonotope); "approx" tests the boxes around the sets, so it can say true for disjoint sets.
//
// Syntax:
//           res = bundle.is_intersecting(S);
//           res = bundle.is_intersecting(S, "approx");
//           res = bundle.is_intersecting(S, "approx", tol);
//           res = bundle.is_intersecting(Z);
//           res = bundle.is_intersecting(Z, method);
//           res = bundle.is_intersecting(Z, method, tol);
//           res = bundle.is_intersecting(I);
//           res = bundle.is_intersecting(I, method);
//           res = bundle.is_intersecting(I, method, tol);
//           res = bundle.is_intersecting(p);
//           res = bundle.is_intersecting(p, method);
//           res = bundle.is_intersecting(p, method, tol);
//
// Inputs:
//           S - a bundle, a zonotope, a box, or points (..., n) of the dimension of bundle
//           method - "exact" (default) or "approx"
//           tol - points: the tolerance of contains; "approx": enlarges the box of S
//           Z - a zonotope
//           I - a box (an interval)
//           p - a tensor
//
// Outputs:
//           res - true if the sets intersect (all points must lie in the bundle); not for a batch
//
// See also: contains, intersect, Interval::is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Why the method is refused, if it is, or the call is for a batch (this bundle or the other set,
/// whose tensors are like `other`).
void aux_check_inputs(const ZonoBundle &bundle, const Tensor &other, const std::string &method) {
    if (method != "exact" && method != "approx") {
        CORA_FAIL(Error::wrong_value,
                  "is_intersecting: the method must be 'exact' or 'approx', got '" + method + "'");
    }
    priv_check_batch((bundle.zonotopes().front()).center().expand_dims(-1), "is_intersecting");
    priv_check_batch(other, "is_intersecting");
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::is_intersecting are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const ZonoBundle &S, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype(), "is_intersecting");
    // the operand's first member is the shape to compare with
    const Tensor other = (S.zonotopes().front()).center().expand_dims(-1);
    priv_check_operand(self, S.dim(), other, "is_intersecting");
    aux_check_inputs(self, other, method);
}

/// Raises if the inputs of ZonoBundle::is_intersecting are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z_,
                      const Zonotope &Z, const std::string &method) {
    check_tol(tol_arg, Z_.front().center().dtype(), "is_intersecting");
    priv_check_operand(self, Z.dim(), Z.center().expand_dims(-1), "is_intersecting");
    aux_check_inputs(self, Z.center().expand_dims(-1), method);
}

/// Raises if the inputs of ZonoBundle::is_intersecting are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const Interval &I, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype(), "is_intersecting");
    priv_check_operand(self, I.dim(), I.inf().expand_dims(-1), "is_intersecting");
    aux_check_inputs(self, I.inf().expand_dims(-1), method);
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

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());

    // 2. the boxes
    if (method == "approx") {
        return interval().is_intersecting(S.interval(), tol).all();
    }
    // 3. else the bundle of both must not be empty
    return !priv_bundle_is_empty(intersect(S));
}

bool ZonoBundle::is_intersecting(const Zonotope &Z, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, Z, method);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());

    // 2. the boxes, or the emptiness of the bundle of both
    if (method == "approx") {
        return interval().is_intersecting(Z.interval(), tol).all();
    }
    // 3. else the bundle of both must not be empty
    return !priv_bundle_is_empty(intersect(Z));
}

bool ZonoBundle::is_intersecting(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, I, method);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());

    // 2. the boxes
    if (method == "approx") {
        return interval().is_intersecting(I, tol).all();
    }
    // 3. the empty box meets nothing; else as for a zonotope
    return !I.is_empty() && !priv_bundle_is_empty(intersect(I));
}

bool ZonoBundle::is_intersecting(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z_.front().center().expand_dims(-1), method);
    }

    // 1. the points are tested with contains, whatever the method
    return contains(p, "exact", tol_arg);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// contains - whether a zonotope bundle contains points, a zonotope, a box or a bundle
//
// The answer is for all points together. A zonotope or a box is inside if every member holds it, a
// bundle if every member holds it by its facets, which is decided on the constrained zonotope of
// the other bundle. The empty box is in every set. Not a batch.
//
// Syntax:
//           res = bundle.contains(p);
//           res = bundle.contains(p, method);
//           res = bundle.contains(p, method, tol);
//           res = bundle.contains(Z);
//           res = bundle.contains(Z, method);
//           res = bundle.contains(Z, method, tol);
//           res = bundle.contains(I);
//           res = bundle.contains(I, method);
//           res = bundle.contains(I, method, tol);
//           res = bundle.contains(S);
//           res = bundle.contains(S, method);
//           res = bundle.contains(S, method, tol);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//           p - points (..., n), one per row
//           Z - a zonotope of dimension n
//           I - a box of dimension n
//           S - a zonotope bundle of dimension n
//           method - how containment is decided:
//             "exact" (default)   points: a linear program on the constrained zonotope; sets: every
//                                 member holds the set
//             "exact:zonotope"    every member holds the points; a set as "exact"
//             "exact:polytope"    the polytope of the bundle decides
//             "approx"            the same as "exact" for points; a set is Error::not_supported
//             any other string is Error::no_specific_alg
//           tol - how far a point or set may lie outside the bundle; default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           res - whether all points, or the set, lie in the bundle
//
// See also: is_intersecting, Zonotope::contains, ConZonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonoBundle/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/mask.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the call is refused: a batch, a method that is unknown, needs Polytope, or is
/// not supported for a set.
void aux_check_inputs(const ZonoBundle &bundle, const std::string &method, bool points) {
    priv_check_batch((bundle.zonotopes().front()).center().expand_dims(-1), "contains");
    const bool known = method == "exact" || method == "exact:zonotope" ||
                       method == "exact:polytope" || method == "approx";
    if (!known) {
        CORA_FAIL(Error::no_specific_alg, "contains: no algorithm '" + method + "' for this set");
    }
    if (method == "approx" && !points) {
        CORA_FAIL(Error::not_supported,
                  std::string("contains: the method 'approx' is not supported for a set; "
                              "use 'exact'"));
    }
}

/// Raises if the points are refused: not (..., n).
void aux_check_points(const ZonoBundle &bundle, const Tensor &p) {
    if (is_vector(p, bundle.dim())) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch,
              "contains: the points must be (..., " + std::to_string(bundle.dim()) +
                  "), one per row, got the shape " + shape_text(p.shape()));
}


// Members -----------------------------------------------------------------------------------------

/// The answer of a member's test as one bool: a mask of points is "every point".
bool aux_every(bool answer) { return answer; }
bool aux_every(const Mask &answer) { return answer.all(); }

/// Whether every member contains the set S (by the member's own exact test).
template <class S>
bool aux_all_members(const ZonoBundle &bundle, const S &set, double tol) {
    for (const Zonotope &Z : bundle.zonotopes()) {
        if (!aux_every(Z.contains(set, "exact", tol))) {
            return false;
        }
    }
    return true;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::contains are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const Tensor &p, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype(), "contains");
    aux_check_points(self, p);
    aux_check_inputs(self, method, true);
}

/// Raises if the inputs of ZonoBundle::contains are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const Zonotope &S, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype(), "contains");
    priv_check_operand(self, S.dim(), S.center().expand_dims(-1), "contains");
    aux_check_inputs(self, method, false);
}

/// Raises if the inputs of ZonoBundle::contains are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const Interval &I, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype(), "contains");
    priv_check_operand(self, I.dim(), I.inf().expand_dims(-1), "contains");
    aux_check_inputs(self, method, false);
}

/// Raises if the inputs of ZonoBundle::contains are wrong.
void aux_check_inputs(const ZonoBundle &self, const Tol &tol_arg, const std::vector<Zonotope> &Z,
                      const ZonoBundle &S, const std::string &method) {
    check_tol(tol_arg, Z.front().center().dtype(), "contains");
    priv_check_operand(self, S.dim(), (S.zonotopes().front()).center().expand_dims(-1), "contains");
    aux_check_inputs(self, method, false);
    priv_check_batch((S.zonotopes().front()).center().expand_dims(-1), "contains");
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Points ------------------------------------------------------------------------------------------

bool ZonoBundle::contains(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, p, method);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());

    // 2. every member holds the points
    if (method == "exact:zonotope") {
        return aux_all_members(*this, p, tol);
    }
    // 3. the polytope of the bundle decides
    if (method == "exact:polytope") {
        return polytope().contains(p, "exact", tol);
    }
    // 4. else the intersection of the members decides
    return con_zonotope().contains(p, "exact", tol);
}


// Sets --------------------------------------------------------------------------------------------

bool ZonoBundle::contains(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, S, method);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());

    // 2. the polytope of the bundle decides
    if (method == "exact:polytope") {
        return polytope().contains(S, "exact", tol);
    }
    // 3. every member contains the zonotope
    return aux_all_members(*this, S, tol);
}

bool ZonoBundle::contains(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, I, method);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());

    // 2. the empty box is in every set
    if (I.is_empty()) {
        return true;
    }
    // 3. the polytope of the bundle decides
    if (method == "exact:polytope") {
        return polytope().contains(I, "exact", tol);
    }
    // 4. every member contains the box
    return aux_all_members(*this, I, tol);
}

bool ZonoBundle::contains(const ZonoBundle &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Z_, S, method);
    }

    // 1. the tolerance
    const double tol = resolve_tol(tol_arg, Z_.front().center().dtype());

    // 2. the polytope of the bundle decides
    if (method == "exact:polytope") {
        return polytope().contains(S, "exact", tol);
    }
    // 3. the other bundle as one constrained zonotope
    const ConZonotope inner = S.con_zonotope();
    // 4. every member must contain it
    for (const Zonotope &Z : Z_) {
        if (!priv_con_zonotope_in_zonotope(inner, Z, tol)) {
            return false;
        }
    }
    // 5. contained
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

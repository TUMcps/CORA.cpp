// is_intersecting - whether a constrained zonotope and a set or points intersect
//
// Two sets intersect if the intersection has a point (a linear program), or, for "approx", if their
// boxes overlap, which can say true for disjoint sets. The sets are compared without tolerance. For
// points all of them must lie in the set. A box without points intersects nothing. Not a batch.
//
// Syntax:
//           res = cz.is_intersecting(S);
//           res = cz.is_intersecting(S, method);
//           res = cz.is_intersecting(S, method, tol);
//           res = cz.is_intersecting(Z);
//           res = cz.is_intersecting(Z, method);
//           res = cz.is_intersecting(Z, method, tol);
//           res = cz.is_intersecting(I);
//           res = cz.is_intersecting(I, method);
//           res = cz.is_intersecting(I, method, tol);
//           res = cz.is_intersecting(p);
//           res = cz.is_intersecting(p, method);
//           res = cz.is_intersecting(p, method, tol);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           S - constrained zonotope of dimension n
//           Z - zonotope of dimension n
//           I - box of dimension n
//           p - points (..., n), one per row
//           method - how the sets are compared:
//             "exact" (default)   a linear program
//             "approx"            the boxes overlap
//           tol - for points, the tolerance of contains; for sets only checked; default: the
//             repository tolerance
//
// Outputs:
//           res - true if the sets (all the points) intersect
//
// See also: intersect, contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the boxes of two sets overlap in every coordinate (an empty box overlaps nothing).
bool aux_boxes_overlap(const Interval &a, const Interval &b) {
    if (a.is_empty() || b.is_empty()) {
        return false;
    }
    return a.inf().subtract(b.sup()).maximum(b.inf().subtract(a.sup())).max().item() <= 0;
}

/// Whether a constrained zonotope and a set meet, by the method (the checks are the caller's).
bool aux_meets(const ConZonotope &cz, const ConZonotope &S, const std::string &method) {
    // the exact test: the intersection has a point; the approximate one: the boxes overlap
    if (method == "approx") {
        return aux_boxes_overlap(cz.interval(), S.interval());
    }
    return !priv_is_empty(priv_host_con_zonotope(cz.intersect(S)));
}

/// Raises if two sets are refused: the method and batch, then the dimension.
void aux_check_inputs(const ConZonotope &cz, const ConZonotope &S, const std::string &method,
                      const char *operation) {
    priv_check_intersecting(method, cz.c().expand_dims(-1), S.c().expand_dims(-1), operation);
    priv_check_pair("is_intersecting", cz, S, true);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::is_intersecting are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol, const Tensor &c,
                      const ConZonotope &S, const std::string &method) {
    check_tol(tol, c.dtype(), "is_intersecting");
    aux_check_inputs(self, S, method, "is_intersecting");
}

/// Raises if the inputs of ConZonotope::is_intersecting are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol, const Tensor &c, const Zonotope &Z,
                      const std::string &method) {
    check_tol(tol, c.dtype(), "is_intersecting");
    aux_check_inputs(self, ConZonotope(Z), method, "is_intersecting");
}

/// Raises if the inputs of ConZonotope::is_intersecting are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol, const Tensor &c, const Interval &I,
                      const std::string &method) {
    check_tol(tol, c.dtype(), "is_intersecting");
    if (!(I.elem_rank() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "is_intersecting: the interval must be a box with column bounds, got the shape " +
                      shape_text(I.inf().shape()));
    }
    // an empty box meets nothing, and is not checked against the set
    if (!I.is_empty()) {
        aux_check_inputs(self, ConZonotope(I), method, "is_intersecting");
    }
}

/// Raises if the inputs of ConZonotope::is_intersecting are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const std::string &method,
                      const Tensor &p) {
    check_tol(tol_arg, c.dtype(), "is_intersecting");
    // points are in the set or not: both types decide by containment, after the checks on p
    priv_check_intersecting_points(method, c, p, "is_intersecting");
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The overloads -----------------------------------------------------------------------------------

bool ConZonotope::is_intersecting(const ConZonotope &S, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol, c_, S, method);
    }

    // 1. CORA compares the sets without a tolerance; it is only checked
    static_cast<void>(resolve_tol(tol, c_.dtype()));

    // 2. whether they meet
    return aux_meets(*this, S, method);
}

// a zonotope is a set without constraints
bool ConZonotope::is_intersecting(const Zonotope &Z, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol, c_, Z, method);
    }

    // 1. a zonotope is a set without constraints
    const ConZonotope S(Z);
    // 2. whether they meet
    return aux_meets(*this, S, method);
}

// a box is a set without constraints; an empty box meets nothing
bool ConZonotope::is_intersecting(const Interval &I, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol, c_, I, method);
    }

    // 1. an empty box meets nothing
    if (I.is_empty()) {
        return false;
    }
    // 2. a box is a set without constraints
    const ConZonotope S(I);
    // 3. whether they meet
    return aux_meets(*this, S, method);
}

bool ConZonotope::is_intersecting(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_, method, p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());

    // 2. a point meets if contained
    return contains(p, "exact", tol).all();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

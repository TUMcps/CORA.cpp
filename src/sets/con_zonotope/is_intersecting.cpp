// is_intersecting - whether a constrained zonotope and a set or points intersect
//
// Two sets intersect if the intersection has a point (a linear program), or, for "approx", if their
// interval enclosures overlap, which can say true for disjoint sets. The sets are compared without
// tolerance. A point intersects if it lies in the set (a flag per point). An interval without
// points intersects nothing. Not a batch.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           res = cz.is_intersecting(S);
//           res = cz.is_intersecting(S, method);
//           res = cz.is_intersecting(S, method, tol);
//           res = cz.is_intersecting(Z, method, tol);
//           res = cz.is_intersecting(I, method, tol);
//           mask = cz.is_intersecting(p, method, tol);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           S - constrained zonotope of dimension n
//           Z - zonotope of dimension n
//           I - interval of dimension n
//           p - points (..., n), one per row
//           method - how the sets are compared (optional):
//             "exact" (default)   a linear program
//             "approx"            the interval enclosures overlap
//           tol - for points, the tolerance of contains; for sets only checked; optional, default:
//             the repository tolerance
//
// Outputs:
//           res - true if the sets intersect
//           mask - for points, one flag per point (...): whether it lies in cz
//
// See also: intersect, contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two intervals overlap in every coordinate (an empty one overlaps nothing).
bool aux_boxes_overlap(const Interval &a, const Interval &b) {
    if (a.is_empty() || b.is_empty()) {
        return false;
    }
    return a.inf().subtract(b.sup()).maximum(b.inf().subtract(a.sup())).max().item() <= 0;
}

/// Whether a constrained zonotope and a set meet, by the method (the checks are the caller's).
bool aux_meets(const ConZonotope &cz, const ConZonotope &S, const std::string &method) {
    // exact: the intersection has a point; approx: the interval enclosures overlap
    if (method == "approx") {
        return aux_boxes_overlap(cz.interval(), S.interval());
    }
    return !priv_is_empty(priv_host_con_zonotope(cz.intersect(S)));
}

/// The flags of the points p (..., n) that contains does not hold, for badly scaled data: a point
/// is apart only where the intersection with it is proved empty.
Mask aux_points_apart(const ConZonotope &cz, const Tensor &p, const Mask &held) {
    if (held.all() || !linprog_badly_scaled({cz.c(), cz.generators(), cz.A(), p})) {
        return held;
    }
    const int64_t n = cz.dim();
    const Tensor rows = p.reshape({p.numel() / n, n});
    std::vector<double> flags = held.tensor().reshape({rows.shape()[0]}).data();
    for (std::size_t k = 0; k < flags.size(); ++k) {
        const Tensor point = rows.slice(0, int64_t(k), int64_t(k) + 1).reshape({n});
        const ConZonotope S(Zonotope(point, point.zeros_like({0, n})));
        flags[k] = flags[k] != 0 || aux_meets(cz, S, "exact") ? 1.0 : 0.0;
    }
    return Mask(Tensor::like(p, flags, held.tensor().shape()));
}

/// Raises if two sets are refused: the method and batch, then the dimension.
void aux_check_inputs(const ConZonotope &cz, const ConZonotope &S, const std::string &method) {
    priv_check_intersecting(method, cz.c().expand_dims(-1), S.c().expand_dims(-1));
    priv_check_pair(cz, S, true);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::is_intersecting are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol, const Tensor &c,
                      const ConZonotope &S, const std::string &method) {
    check_tol(tol, c.dtype());
    aux_check_inputs(self, S, method);
}

/// Raises if the inputs of ConZonotope::is_intersecting are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol, const Tensor &c, const Zonotope &Z,
                      const std::string &method) {
    check_tol(tol, c.dtype());
    aux_check_inputs(self, ConZonotope(Z), method);
}

/// Raises if the inputs of ConZonotope::is_intersecting are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol, const Tensor &c, const Interval &I,
                      const std::string &method) {
    check_tol(tol, c.dtype());
    if (!(I.elem_rank() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the interval must have column bounds, got the shape " +
                      shape_text(I.inf().shape()));
    }
    // an empty interval meets nothing, and is not checked against the set
    if (!I.is_empty()) {
        aux_check_inputs(self, ConZonotope(I), method);
    }
}

/// Raises if the inputs of ConZonotope::is_intersecting are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const std::string &method,
                      const Tensor &p) {
    check_tol(tol_arg, c.dtype());
    // points are in the set or not: both types decide by containment, after the checks on p
    priv_check_intersecting_points(method, c, p);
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

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(S);
    // 2. CORA compares the sets without a tolerance; it is only checked
    static_cast<void>(resolve_tol(tol, c_.dtype()));

    // 3. whether they meet
    return aux_meets(*this, S, method);
}

// a zonotope is a set without constraints
bool ConZonotope::is_intersecting(const Zonotope &Z, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol, c_, Z, method);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(Z);
    // 2. a zonotope is a set without constraints
    const ConZonotope S(Z);
    // 3. whether they meet
    return aux_meets(*this, S, method);
}

// an interval is a set without constraints; an empty interval meets nothing
bool ConZonotope::is_intersecting(const Interval &I, const std::string &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol, c_, I, method);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(I);
    // 2. an empty interval meets nothing
    if (I.is_empty()) {
        return false;
    }
    // 3. an interval is a set without constraints
    const ConZonotope S(I);
    // 4. whether they meet
    return aux_meets(*this, S, method);
}

Mask ConZonotope::is_intersecting(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_, method, p);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, c_.dtype(), *this, p);

    // 2. a point meets if contained
    const Mask held = contains(p, "exact", tol);
    // 3. badly scaled, "not contained" may mean "not proved"
    return aux_points_apart(*this, p, held);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

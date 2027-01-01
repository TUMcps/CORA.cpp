// is_intersecting - whether an ellipsoid meets points, an ellipsoid or a zonotope-like set
//
// For points the answer is whether each lies in the ellipsoid (contains). For an ellipsoid an empty
// one meets nothing, and if one is a point (up to tol) the other must contain it. Two proper
// ellipsoids meet if the distance of the one to the other is at most the tolerance of E: that
// distance is the ellipsoid measure (x - q)' Q^-1 (x - q) - 1, dimensionless, so tol is no length
// there, and while the programs are checked (linprog_checked) false is proved if both have an
// interior (priv_exact_meets). Not a batch. Data that is not finite is refused.
//
// A zonotope, an interval, a constrained (polynomial) zonotope, a bundle or a polynomial zonotope S
// has no exact test (Error::no_exact_alg). "approx" bounds the quadratic form over S by the
// interval enclosure of its quadratic map and answers true if that range meets [0, 1]: false is
// certain, true says nothing. A degenerate ellipsoid is first widened in its null directions to
// 2 tol(E) times its largest singular value. A point ellipsoid meets S if S contains it.
//
// Syntax:
//           mask = E.is_intersecting(p);
//           mask = E.is_intersecting(p, tol);
//           mask = E.is_intersecting(p, method);
//           mask = E.is_intersecting(p, method, tol);
//           res = E.is_intersecting(S, method, tol);
//           res = E.is_intersecting(Z, method, tol);
//           res = E.is_intersecting(I, method, tol);
//           res = E.is_intersecting(C, method, tol);
//           res = E.is_intersecting(B, method, tol);
//           res = E.is_intersecting(pZ, method, tol);
//           res = E.is_intersecting(cPZ, method, tol);
//
// Inputs:
//           E - ellipsoid of dimension n, not a batch
//           p - points (..., n), one per row
//           S - ellipsoid of dimension n
//           Z - a zonotope of dimension n
//           I - an interval of dimension n
//           C - a constrained zonotope of dimension n
//           B - a zonotope bundle of dimension n
//           pZ - a polynomial zonotope of dimension n
//           cPZ - a constrained polynomial zonotope of dimension n
//           method - how the sets are compared (optional):
//             "exact" (default)   decided as described
//             "approx"            the same as "exact" for points and ellipsoids; for Z, I, C, B
//                                 and pZ (default there) the interval test above; "exact"
//                                 raises there
//           tol - what counts as a point; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           mask - for each point (...), whether it lies in E
//           res - whether E and S meet; for Z, I, C, B and pZ, false only if they do not
//
// See also: contains, distance, quad_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Victor Gassmann, Mark Wetzlinger
// CORA: contSet/@ellipsoid/isIntersecting_.m
// CORA: contSet/@ellipsoid/private/priv_isIntersectingMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/ellipsoid/private/priv.h"
#include "sets/ellipsoid/private/priv_exact_shape.h"

#include <array>
#include <cstdint>
#include <string>
#include <type_traits>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The shape matrix of E, a degenerate one widened in its null directions to 2 tol times the
/// largest singular value (so that it can be inverted).
Tensor aux_invertible_shape(const Ellipsoid &E) {
    // 1. a full-rank shape matrix stays
    if (priv_is_full_dim_tolerance(E, E.tol())) {
        return E.Q();
    }
    // 2. the decomposition and the rank
    const std::array<Tensor, 3> usv = E.Q().svd();
    const Tensor &s = usv[1];
    const Tensor rank = priv_rank(E.Q(), E.tol());
    // 3. the null directions weigh 2 tol max(s)
    const Tensor widened = Tensor::where(s.arange_like(s.numel()).less(rank), s,
                                         s.max().multiply(s.full_like(s.shape(), 2.0 * E.tol())));
    // 4. U diag(s') U'
    return usv[0].multiply(widened).matmul(usv[0].matrix_transpose());
}

/// Whether the points of the set Z can have (x - q)' Q^-1 (x - q) in [0, 1]: the interval
/// enclosure of the quadratic map of Z - q meets [0, 1].
template <class SetT>
bool aux_form_meets_unit(const Ellipsoid &E, const SetT &Z) {
    // 1. the set around the origin
    const SetT shifted = [&] {
        if constexpr (std::is_same_v<SetT, Interval>) {
            return Z - E.q();
        } else {
            return Z.plus(-E.q());
        }
    }();
    // 2. the interval enclosure of x' Q^-1 x
    const Interval range = shifted.quad_map({aux_invertible_shape(E).inv()}).interval();
    // 3. the interval [0, 1]
    const Interval unit(range.inf().zeros_like(), range.inf().ones_like());
    // 4. they meet
    return !range.intersect(unit).is_empty();
}

/// Whether the point q lies in the set Z (for a polynomial zonotope, in its enclosing zonotope).
template <class SetT>
bool aux_has_point(const SetT &Z, const Tensor &q, double tol) {
    return Z.contains(q, "exact", tol).all();
}
bool aux_has_point(const PolyZonotope &Z, const Tensor &q, double tol) {
    return Z.zonotope().contains(q, "exact", tol).all();
}
bool aux_has_point(const ConPolyZono &Z, const Tensor &q, double tol) {
    return Z.zonotope().contains(q, "exact", tol).all();
}

/// The test of an ellipsoid against a set of the zonotope kind, by the method.
template <class SetT>
bool aux_intersects_set(const Ellipsoid &E, const SetT &S, const std::string &method, Tol tol_arg) {
    // 1. the method
    detail::check_predicate_method(method);
    if (method == "exact") {
        CORA_FAIL(Error::no_exact_alg, "there is no exact test of an ellipsoid against a " +
                                           std::string(S.class_name()) + "; use method 'approx'");
    }
    // 2. tolerance
    const double tol = resolve_tol(tol_arg, E.Q().dtype());
    // 3. empty: no
    if (priv_is_empty(E) || S.representsa("emptySet", 0.0)) {
        return false;
    }
    // 4. a point ellipsoid meets S if S contains it
    if (priv_is_point(E)) {
        return aux_has_point(S, E.q(), tol);
    }
    // 5. the range of the quadratic form over S meets [0, 1]
    return aux_form_meets_unit(E, S);
}

/// Raises if the inputs of Ellipsoid::is_intersecting with a set of the zonotope kind are wrong.
void aux_check_inputs(const Ellipsoid &self, int64_t dim, const Tol &tol_arg, const Tensor &Q) {
    if (!(Q.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single ellipsoid, not a batch"));
    }
    if (!(dim == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(dim));
    }
    check_tol(tol_arg, Q.dtype());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::is_intersecting are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tol &tol_arg, const Tensor &Q, const Tensor &p) {
    check_tol(tol_arg, Q.dtype());
    if (!(p.defined() && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the points must be (..., " +
                                                 std::to_string(self.dim()) +
                                                 "), one per row, got the shape " +
                                                 (p.defined() ? shape_text(p.shape()) : "()"));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::is_intersecting are wrong.
void aux_check_inputs(const Ellipsoid &self, const Ellipsoid &S, const Tol &tol_arg,
                      const Tensor &Q) {
    if (!(Q.ndim() == 2 && S.Q().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports single ellipsoids, not a batch"));
    }
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the ellipsoids differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
    check_tol(tol_arg, Q.dtype());
}

/// Whether two non-empty ellipsoids meet: a point by containment in the other, else by the least
/// measure of the one against the other, at most the tolerance of the ellipsoid.
bool aux_meets(const Ellipsoid &E, const Ellipsoid &S, double tol) {
    const auto is_point = [&](const Ellipsoid &P) {
        return within_tol(P.Q(), P.Q().zeros_like(), tol).min().item() != 0.0;
    };
    if (is_point(E)) {
        return S.contains(E.q(), "exact", tol).all();
    }
    if (is_point(S)) {
        return E.contains(S.q(), "exact", tol).all();
    }
    // checked: apart only with a proof
    if (linprog_checked() && priv_is_full_dim_tolerance(E, E.tol()) &&
        priv_is_full_dim_tolerance(S, S.tol())) {
        return priv_exact_meets(E, S, E.tol());
    }
    const double value = E.distance(S);
    return value < E.tol() || within_tol(value, E.tol(), E.tol());
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask Ellipsoid::is_intersecting(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Q_, p);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Q_.dtype(), *this, p);

    // 2. a point meets the ellipsoid if it lies in it
    return contains(p, "exact", tol);
}

bool Ellipsoid::is_intersecting(const Ellipsoid &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S, tol_arg, Q_);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Q_.dtype(), *this, S);
    // 2. empty: no
    if (priv_is_empty(*this) || priv_is_empty(S)) {
        return false;
    }
    // 3. a point meets the other ellipsoid if it lies in it, else the distance decides
    return aux_meets(*this, S, tol);
}

bool Ellipsoid::is_intersecting(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S.dim(), tol_arg, Q_);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(S);
    // 2. the test of the zonotope kind
    return aux_intersects_set(*this, S, method, tol_arg);
}

bool Ellipsoid::is_intersecting(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I.dim(), tol_arg, Q_);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(I);
    // 2. the test of the zonotope kind
    return aux_intersects_set(*this, I, method, tol_arg);
}

bool Ellipsoid::is_intersecting(const ConZonotope &S, const std::string &method,
                                Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S.dim(), tol_arg, Q_);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(S);
    // 2. the test of the zonotope kind
    return aux_intersects_set(*this, S, method, tol_arg);
}

bool Ellipsoid::is_intersecting(const ZonoBundle &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S.dim(), tol_arg, Q_);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(S);
    // 2. the test of the zonotope kind
    return aux_intersects_set(*this, S, method, tol_arg);
}

bool Ellipsoid::is_intersecting(const ConPolyZono &S, const std::string &method,
                                Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S.dim(), tol_arg, Q_);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(S);
    // 2. the test of the zonotope kind
    return aux_intersects_set(*this, S, method, tol_arg);
}

bool Ellipsoid::is_intersecting(const PolyZonotope &S, const std::string &method,
                                Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S.dim(), tol_arg, Q_);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(S);
    // 2. the test of the zonotope kind
    return aux_intersects_set(*this, S, method, tol_arg);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

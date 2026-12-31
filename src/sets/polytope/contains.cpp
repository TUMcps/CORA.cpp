// contains - whether a polytope contains points or a set
//
// A halfspace polytope holds a point if every row holds, decided exactly (priv_contains_points),
// and a set if the set's bound along every row (an equality both ways), rounded up, is at most the
// offset (priv_rows_hold, priv_contains_rows; a proof while the programs are checked). A given tol
// is a distance in the max norm and outside the proof: a point is held if some point of P is at
// most tol from it (a halfspace moved out by tol * |a|_1 refuses at once, a linear program decides
// the rest), and so are the corners of an interval, a zonotope of at most 12 generators, a polygon
// or a vertex polytope. Any other set is held if it keeps within the moved halfspaces; near a sharp
// corner this can accept more than tol. A tol of rounding size (at most 100 eps) keeps |a x - b| <=
// tol. Every other form (vertices, other sets) is decided by priv_contains_solver, without a proof.
// R^n holds everything and is held only by itself; the empty set holds only the empty set. Points
// are decided one by one; only the verdict is returned. Not a batch. Data that is not finite is
// refused.
//
// Syntax:
//           mask = P.contains(p);
//           mask = P.contains(p, method);
//           mask = P.contains(p, method, tol);
//           res = P.contains(S, method, tol);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           p - points (..., N, n), or one point (n)
//           S - a set of dimension n with a support function: an interval, a zonotope, a
//             polytope, ...
//           method - how containment is decided (optional):
//             "exact" (default)   by the form of the polytope
//             "exact:venum"       with the vertices of P
//             "exact:polymax"     with the halfspaces of P
//             "approx"            as "exact" for an interval or a zonotope, else
//                                 Error::not_supported
//           tol - how far a point or a set may lie outside, max norm; optional, default 0
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n)
//           res - true if the whole set S is in P
//
// See also: Polytope::intersect, ConZonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Viktor Kotsev, Adrian Kulmburg, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polytope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/methods.h"
#include "cora/sets/polytope/polytope.h"
#include "global/format.h"
#include "global/tensor/derived.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"

#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks and points -------------------------------------------------------------------------------

/// Raises if the method is refused.
void aux_check_method(const std::string &method) {
    if (methods::polytope_contains().has(method)) {
        return;
    }
    CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for this set");
}

/// The shape of the points p (..., N, n) without their last axis: that of the flags.
Shape aux_batch(const Tensor &p) {
    Shape batch = p.shape();
    batch.pop_back();
    return batch;
}

/// The flags of the points (N, n) against the polytope P by the routes of a point cloud: the
/// halfspaces if P has them, else the vertices.
Tensor aux_flags_in_polytope(const Polytope &P, const Tensor &p, double tol) {
    if (P.is_h_rep()) {
        return priv_flags_in_halfspaces({P.A(), P.b(), P.Ae(), P.be()}, p, tol);
    }
    if (P.dim() == 1) {
        const Tensor out =
            distance_beyond_rounding(tol) > 0 ? outside_reach(tol, p.abs()) : p.zeros_like();
        const Tensor lo = P.V().min(), hi = P.V().max();
        return (p + out).greater_equal(lo).multiply((p - out).less_equal(hi)).squeeze(-1);
    }
    const Rows vertices = priv_host_points(P.V());
    std::vector<double> flags;
    for (const Row &x : priv_host_points(p)) {
        flags.push_back(priv_point_in_vertices(vertices, P.dim(), x, tol) ? 1.0 : 0.0);
    }
    return Tensor::like(p, flags, Shape{p.size(0)});
}


// Sets --------------------------------------------------------------------------------------------

/// Fails for a batch of polytopes.
void aux_require_single(const Tensor &like) {
    if (like.ndim() != 2) {
        CORA_FAIL(Error::not_supported, "a single polytope is supported, not a batch");
    }
}

/// The flags of the points p (..., n), one per point, of the single polytope P; no point passes.
Tensor aux_flags(const Polytope &P, const Tensor &p, double tol) {
    if (P.is_h_rep()) {
        aux_require_single(P.A());
    }
    if (p.numel() == 0) {
        // no point to test, or points of R^0: each is in unless P is empty
        const bool none = P.dim() == 0 && priv_polytope_is_empty(P);
        return p.full_like(aux_batch(p), none ? 0.0 : 1.0);
    }
    return aux_flags_in_polytope(P, p.reshape({p.numel() / P.dim(), P.dim()}), tol);
}

/// Whether S is the empty set (an interval without bounds, a polytope without points).
bool aux_is_empty(const ContSet &S) {
    if (S.class_id() == ClassId::empty_set) {
        return true;
    }
    if (S.class_id() == ClassId::interval) {
        return static_cast<const Interval &>(S).is_empty();
    }
    if (S.class_id() == ClassId::polytope) {
        return priv_polytope_is_empty(static_cast<const Polytope &>(S));
    }
    return false;
}


// Steps -------------------------------------------------------------------------------------------

/// The stored matrix of the polytope: the rows of its halfspaces or its vertices.
const Tensor &aux_like(const Polytope &P) { return P.is_h_rep() ? P.A() : P.V(); }
/// Whether P contains S where the answer is clear without looking at the form: R^n holds every set,
/// and only R^n holds R^n; the empty set is in every set, and no other set is in the empty set.
/// Nothing for the others.
std::optional<bool> aux_trivial(const Polytope &P, const ContSet &S, const std::string &method) {
    if (priv_is_fullspace(P)) {
        return true;
    }
    if (S.class_id() == ClassId::fullspace) {
        return false;
    }
    if (aux_is_empty(S)) {
        return true;
    }
    if (priv_polytope_is_empty(P)) {
        return false;
    }
    if (method == "approx" && S.class_id() != ClassId::interval &&
        S.class_id() != ClassId::zonotope) {
        CORA_FAIL(Error::not_supported, "'approx' needs a zonotope or an interval");
    }
    return std::nullopt;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::contains are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &A, const Tensor &V,
                      const std::string &method, const Tensor &p) {
    check_tol(tol_arg, (self.is_h_rep() ? A : V).dtype());
    aux_check_method(method);
    if (!(p.defined() && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the points must be (..., " +
                                                 std::to_string(self.dim()) +
                                                 "), one per row, got the shape " +
                                                 (p.defined() ? shape_text(p.shape()) : "()"));
    }
}

/// Raises if the inputs of Polytope::contains are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &like,
                      const std::string &method, const ContSet &S) {
    check_tol(tol_arg, like.dtype());
    aux_check_method(method);
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// Whether the rows of one halfspace polytope follow from those of another, for a tolerance of
/// rounding size; nothing for other sets. The programs are checked on every backend, since the
/// verdict rests on their bounds.
std::optional<bool> aux_by_rows(const Polytope &P, const ContSet &S, const std::string &method,
                                double tol) {
    if (distance_beyond_rounding(tol) != 0 || !P.is_h_rep() || method == "exact:venum" ||
        S.class_id() != ClassId::polytope || !static_cast<const Polytope &>(S).is_h_rep()) {
        return std::nullopt;
    }
    const LinProgCheckScope checked("on");
    const HostH inner = priv_host_h(static_cast<const Polytope &>(S).constraints());
    return priv_contains_rows(priv_host_h(P.constraints()), inner, tol);
}

/// Whether P contains the set S by the method.
bool aux_contains_set(const Polytope &P, const ContSet &S, const std::string &method, double tol) {
    // a single polytope
    aux_require_single(aux_like(P));
    // the clear cases
    if (const std::optional<bool> trivial = aux_trivial(P, S, method)) {
        return *trivial;
    }
    // at tolerance 0 the rows are proven by the directed bounds of the set
    if (tol == 0 && P.is_h_rep() && method != "exact:venum" && priv_takes_row_bounds(S)) {
        return priv_rows_hold(priv_host_h(P.constraints()), S);
    }
    // up to rounding, halfspaces by the certified programs of their rows
    if (const std::optional<bool> held = aux_by_rows(P, S, method, tol)) {
        return *held;
    }
    // else by the form of the polytope, without a proof
    return priv_contains_by_form(P, S, method == "exact:venum", method == "exact:polymax", tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask priv_contains_by(const Polytope &P, const methods::PolytopeOperand &operand,
                      const std::string &method, double tol) {
    // check inputs
    InputChecks checks;

    // 1. points: R^n holds every point, else their flags as rows
    if (const Tensor *const *given = std::get_if<const Tensor *>(&operand)) {
        const Tensor &p = **given;
        const Shape batch = aux_batch(p);
        if (priv_is_fullspace(P)) {
            return Mask(p.full_like(batch, 1.0));
        }
        return Mask(aux_flags(P, p, tol).reshape(batch));
    }
    // 2. a set
    const ContSet &S = *std::get<const ContSet *>(operand);
    return {aux_contains_set(P, S, method, tol), aux_like(P)};
}


// Points ------------------------------------------------------------------------------------------

Mask Polytope::contains(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, A_, V_, method, p);
    }

    // 1. operands of one backend, device and dtype, also from within an operation
    cora::detail::check_pair(aux_like(*this), p);
    // 2. the tolerance, of finite data only; a point is held exactly unless the caller says else
    const Tol given = tol_arg || current_tolerance() ? tol_arg : Tol(0.0);
    const double tol = priv_finite_tol(given, aux_like(*this).dtype(), *this, p);
    // 3. by the method of that name, of the library or an own one
    return methods::polytope_contains().call(method, *this, &p, tol);
}

Mask Polytope::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}


// Sets --------------------------------------------------------------------------------------------

bool Polytope::contains(const ContSet &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, aux_like(*this), method, S);
    }

    // 1. operands of one backend, device and dtype, also from within an operation
    priv_check_places(*this, S);
    // 2. the tolerance, of finite data only; a set is held exactly unless the caller says else
    const double tol =
        priv_finite_tol(tol_arg ? tol_arg : Tol(0.0), aux_like(*this).dtype(), *this, S);
    // 3. by the method of that name, of the library or an own one
    return methods::polytope_contains().call(method, *this, &S, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

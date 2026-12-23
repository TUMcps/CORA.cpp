// contains - whether a polytope contains points or a set
//
// A halfspace polytope holds a point if every row is violated by at most tol (absolute); at tol 0
// that is decided exactly (priv_contains_exact). It holds a set, without a tolerance unless the
// caller passes one ("within tol"), if the set's bound along every row (an equality both ways) is
// at most the offset: rounded up where priv_takes_row_bounds (priv_rows_hold, a proof). A polytope
// with vertices counts as its points: a point is a vertex up to tol or a convex combination of
// them, a set is tested on the halfspaces of P. R^n holds everything and is held only by itself;
// the empty set holds only the empty set. In one dimension a set is its two bounds. Points are
// decided one by one; only the verdict is returned. Not a batch. Data that is not finite is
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
//           tol - how far a point or a set may lie outside, absolute; optional, default: the
//             repository tolerance for points, 0 for a set
//
// Outputs:
//           mask - one flag per point (..., N), or one flag (...) for a point (n)
//           res - true if the whole set S is in P
//
// See also: Polytope::intersect, ConZonotope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Viktor Kotsev, Adrian Kulmburg, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polytope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/polytope.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks and points -------------------------------------------------------------------------------

/// Raises if the method is refused.
void aux_check_method(const std::string &method) {
    if (method == "exact" || method == "exact:venum" || method == "exact:polymax" ||
        method == "approx") {
        return;
    }
    CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for this set");
}

/// Whether every entry of a 0/1 mask is 1 (true for none).
bool aux_all(const Tensor &mask) { return mask.numel() == 0 || mask.min().item() == 1.0; }

/// The shape of the points p (..., N, n) without their last axis: that of the flags.
Shape aux_batch(const Tensor &p) {
    Shape batch = p.shape();
    batch.pop_back();
    return batch;
}

/// The flags of the points (N, n), one per row, against the halfspaces up to tol: 1 where the
/// offsets of the rows are at most tol and those of the equalities at most tol in magnitude
/// (A x on columns). At the tolerance 0 the rows are decided in exact arithmetic.
Tensor aux_flags_in_halfspaces(const Polytope::Constraints &C, const Tensor &points, double tol) {
    if (tol == 0) {
        return Tensor::like(points, priv_contains_exact(priv_host_h(C), priv_host_points(points)),
                            Shape{points.size(0)});
    }
    const Tensor p = points.matrix_transpose();
    Tensor flags = points.full_like(Shape{points.size(0)}, 1.0);
    if (C.b.numel() > 0) {
        flags = flags.minimum((C.A.matmul(p) - C.b.expand_dims(-1))
                                  .scalar_op(Tensor::Binary::less_equal, tol)
                                  .min(-2));
    }
    if (C.be.numel() > 0) {
        flags = flags.minimum((C.Ae.matmul(p) - C.be.expand_dims(-1))
                                  .abs()
                                  .scalar_op(Tensor::Binary::less_equal, tol)
                                  .min(-2));
    }
    return flags;
}

/// Whether the points (N, n) satisfy the halfspaces up to tol.
bool aux_points_in_halfspaces(const Polytope::Constraints &C, const Tensor &points, double tol) {
    return aux_all(aux_flags_in_halfspaces(C, points, tol));
}

/// Whether the point x is in the convex hull of the vertices of a single polytope: a vertex up to
/// tol, or a convex combination of them.
bool aux_point_in_vertices(const Rows &vertices, int64_t n, const Row &x, double tol) {
    for (const Row &v : vertices) {
        bool same = true;
        for (int64_t i = 0; i < n; ++i) {
            same = same && within_tol(x[i], v[i], tol);
        }
        if (same) {
            return true;
        }
    }
    return priv_in_hull(vertices, x);
}

/// Whether the points (N, n) are in the convex hull of the vertices of a single polytope.
bool aux_points_in_vertices(const Rows &vertices, int64_t n, const Tensor &p, double tol) {
    const Rows points = priv_host_points(p);
    for (const Row &x : points) {
        if (!aux_point_in_vertices(vertices, n, x, tol)) {
            return false;
        }
    }
    return true;
}

/// The flags of the points (N, n) against the polytope P by the routes of a point cloud: the
/// halfspaces if P has them, else the vertices.
Tensor aux_flags_in_polytope(const Polytope &P, const Tensor &p, double tol) {
    if (P.is_h_rep()) {
        return aux_flags_in_halfspaces({P.A(), P.b(), P.Ae(), P.be()}, p, tol);
    }
    if (P.dim() == 1) {
        const Tensor lo = P.V().min(), hi = P.V().max();
        return p.greater_equal(lo).multiply(p.less_equal(hi)).squeeze(-1);
    }
    const Rows vertices = priv_host_points(P.V());
    std::vector<double> flags;
    for (const Row &x : priv_host_points(p)) {
        flags.push_back(aux_point_in_vertices(vertices, P.dim(), x, tol) ? 1.0 : 0.0);
    }
    return Tensor::like(p, flags, Shape{p.size(0)});
}


// Sets --------------------------------------------------------------------------------------------

/// The support function of a set along a direction (a host row).
double aux_support(const ContSet &S, const Tensor &like, const Row &direction) {
    if (S.class_id() == ClassId::polytope) {
        const Polytope &Q = static_cast<const Polytope &>(S);
        // a proven bound, whatever the backend: the verdict rests on it
        const LinProgCheckScope checked("on");
        return priv_support(priv_host_h(Q.constraints()), direction, true).value;
    }
    const Tensor value = S.support_function(priv_vector_tensor(like, direction));
    if (value.numel() != 1) {
        CORA_FAIL(Error::not_supported, "the set must be a single set, not a batch");
    }
    priv_check_points(value);
    return value.item();
}

/// Whether the polytope contains the bounds of the 1D set S.
bool aux_contains_hull(const Polytope &P, const ContSet &S, double tol) {
    const Interval hull = S.interval();
    return P.contains(Tensor::stack({hull.inf(), hull.sup()}, 0), "exact", tol).all();
}

/// Whether the set S is inside the halfspaces C of P: its support function along each row (an
/// equality both ways) is at most the offset.
bool aux_set_in_halfspaces(const Polytope::Constraints &C, const ContSet &S, double tol) {
    const HostH H = priv_host_h(C);
    const auto [rows, offsets] = priv_equality_to_inequality(H);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const double bound = aux_support(S, C.A, rows[i]);
        // (written so that a NaN bound is not inside)
        if (!(bound <= offsets[i]) && !within_tol(offsets[i], bound, tol)) {
            return false;
        }
    }
    return true;
}

/// A polytope with vertices counts as the points of its vertices.
const Polytope *aux_vertex_polytope(const ContSet &S) {
    if (S.class_id() != ClassId::polytope) {
        return nullptr;
    }
    const Polytope &Q = static_cast<const Polytope &>(S);
    return Q.is_v_rep() ? &Q : nullptr;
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

/// Fails for a batch of polytopes.
void aux_require_single(const Tensor &like) {
    if (like.ndim() != 2) {
        CORA_FAIL(Error::not_supported, "a single polytope is supported, not a batch");
    }
}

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

/// Whether P contains S, by the form of P ('exact'), its vertices ('exact:venum') or its rows
/// ('exact:polymax').
bool aux_contains_by_form(const Polytope &P, const ContSet &S, const std::string &method,
                          double tol) {
    const Polytope *vertex_set = aux_vertex_polytope(S);
    const bool by_vertices =
        method == "exact:venum" || (method != "exact:polymax" && !P.is_h_rep());
    if (by_vertices && vertex_set) {
        const Rows vertices = priv_polytope_vertices(P);
        return aux_points_in_vertices(vertices, P.dim(), vertex_set->V(), tol);
    }
    // all vertex polytopes are bounded, so an unbounded set is not in one
    if (by_vertices && S.class_id() == ClassId::polytope &&
        !priv_polytope_solver_bounded(static_cast<const Polytope &>(S))) {
        return false;
    }
    const Polytope::Constraints C = P.constraints();
    if (vertex_set) {
        return aux_points_in_halfspaces(C, vertex_set->V(), tol);
    }
    return aux_set_in_halfspaces(C, S, tol);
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

} // namespace


// ===========================================  MAIN  =========================================== //

// Points ------------------------------------------------------------------------------------------

Mask Polytope::contains(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, A_, V_, method, p);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, aux_like(*this).dtype(), *this, p);
    // 2. the shape of the flags: that of the points without their last axis
    const Shape batch = aux_batch(p);
    // 3. R^n holds every point
    if (priv_is_fullspace(*this)) {
        return Mask(p.full_like(batch, 1.0));
    }
    // 4. a single polytope
    if (is_h_rep()) {
        aux_require_single(A_);
    }
    // 5. no point to test
    if (p.numel() == 0) {
        return Mask(p.full_like(batch, 1.0));
    }
    // 6. the flags of the points as rows
    const Tensor flags = aux_flags_in_polytope(*this, p.reshape({p.numel() / dim(), dim()}), tol);
    // 7. the mask
    return Mask(flags.reshape(batch));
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

    // 1. the tolerance, of finite data only; a set is held exactly unless the caller says else
    const double tol =
        priv_finite_tol(tol_arg ? tol_arg : Tol(0.0), aux_like(*this).dtype(), *this, S);
    // 2. a single polytope
    aux_require_single(aux_like(*this));
    // 3. the clear cases
    const std::optional<bool> trivial = aux_trivial(*this, S, method);
    // 4. the answer, if clear
    if (trivial) {
        return *trivial;
    }
    // 5. at tolerance 0 the rows are proven by the directed bounds of the set
    if (tol == 0 && is_h_rep() && method != "exact:venum" && priv_takes_row_bounds(S)) {
        return priv_rows_hold(priv_host_h(constraints()), S);
    }
    // 6. in 1D a set is its two bounds
    if (dim() == 1) {
        return aux_contains_hull(*this, S, tol);
    }
    // 7. by the form of the polytope
    return aux_contains_by_form(*this, S, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

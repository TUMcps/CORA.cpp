// priv_contains_solver - containment in a polytope on the routes no theorem covers
//
// Vertices decide with a program: a point of a vertex polytope is one of its vertices up to tol or
// a convex combination of them. A set is held by its support function along every row (an equality
// both ways), at the rounding of that support function; a polytope with vertices counts as its
// points, and in one dimension a set is its two bounds. No true here is a proof; halfspaces
// against points and the sets of priv_takes_row_bounds at tolerance 0 are in contains.
//
// Syntax:
//           res = priv_point_in_vertices(vertices, n, x, tol);
//           res = priv_contains_by_form(P, S, venum, polymax, tol);
//
// Inputs:
//           vertices - the vertices of a polytope of dimension n, as rows
//           x - a point of dimension n
//           P - a single polytope
//           S - a set of the dimension of P with a support function
//           venum - whether the vertices were asked for
//           polymax - whether the rows were asked for
//           tol - how far the point or the set may lie outside, absolute
//
// Outputs:
//           res - true if the point or the set is in the polytope, by the solver's or the rounded
//             answer
//
// See also: Polytope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Viktor Kotsev, Adrian Kulmburg, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polytope/contains_.m
// CORA.cpp: coracpp/polytope/contains_solver

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Routes ------------------------------------------------------------------------------------------

/// Whether every entry of a 0/1 mask is 1 (true for none).
bool aux_all(const Tensor &mask) { return mask.numel() == 0 || mask.min().item() == 1.0; }

/// Whether the points (N, n) are in the convex hull of the vertices of a single polytope.
bool aux_points_in_vertices(const Rows &vertices, int64_t n, const Tensor &p, double tol) {
    const Rows points = priv_host_points(p);
    for (const Row &x : points) {
        if (!priv_point_in_vertices(vertices, n, x, tol)) {
            return false;
        }
    }
    return true;
}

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
        // at a distance, the halfspace is moved out
        const double reach = priv_row_reach(rows[i], tol);
        // (written so that a NaN bound is not inside)
        if (!(bound <= offsets[i]) && !within_distance(offsets[i], bound, reach)) {
            return false;
        }
    }
    return true;
}


// Sets --------------------------------------------------------------------------------------------

/// The corners (N, n) of S, one per row, where they are cheap: a polygon's vertices, and the
/// corners of an interval or a zonotope of few generators; nothing for the others.
std::optional<Tensor> aux_cheap_corners(const ContSet &S) {
    if (S.class_id() == ClassId::polygon) {
        return S.vertices();
    }
    const bool box = S.class_id() == ClassId::interval;
    if (box && !static_cast<const Interval &>(S).is_bounded().all()) {
        return std::nullopt;
    }
    if (!box && S.class_id() != ClassId::zonotope) {
        return std::nullopt;
    }
    const Zonotope Z =
        (box ? static_cast<const Interval &>(S).zonotope() : static_cast<const Zonotope &>(S))
            .compact();
    if (Z.center().ndim() != 1 || Z.nr_generators() > Zonotope::kMaxCornerGenerators) {
        return std::nullopt;
    }
    return Z.corners();
}

const Polytope *aux_vertex_polytope(const ContSet &S) {
    if (S.class_id() != ClassId::polytope) {
        return nullptr;
    }
    const Polytope &Q = static_cast<const Polytope &>(S);
    return Q.is_v_rep() ? &Q : nullptr;
}

/// The points that stand for S in the rows of P: its vertices if it is a vertex set, at a distance
/// beyond rounding also its cheap corners; else nothing.
std::optional<Tensor> aux_points_of(const Polytope *vertex_set, const ContSet &S, double tol) {
    if (vertex_set) {
        return vertex_set->V();
    }
    return distance_beyond_rounding(tol) > 0 ? aux_cheap_corners(S) : std::nullopt;
}

/// The answer by the vertices of P, where they are asked for and give one: all points of a vertex
/// set, and false for an unbounded polytope, as all vertex polytopes are bounded.
std::optional<bool> aux_decided_by_vertices(const Polytope &P, const ContSet &S,
                                            const Polytope *vertex_set, bool asked, double tol) {
    if (asked && vertex_set) {
        const Rows vertices = priv_polytope_vertices(P);
        return aux_points_in_vertices(vertices, P.dim(), vertex_set->V(), tol);
    }
    if (asked && S.class_id() == ClassId::polytope &&
        !priv_polytope_solver_bounded(static_cast<const Polytope &>(S))) {
        return false;
    }
    return std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// Whether the point x is at most tol from the convex hull of the vertices of a single polytope:
/// a vertex up to tol, a convex combination of them, or by a program.
bool priv_point_in_vertices(const Rows &vertices, int64_t n, const Row &x, double tol) {
    // 1. a vertex up to tol
    for (const Row &v : vertices) {
        bool same = true;
        for (int64_t i = 0; i < n; ++i) {
            same = same && within_distance(x[i], v[i], tol);
        }
        if (same) {
            return true;
        }
    }
    // 2. else a convex combination, or at a distance one at most tol away
    return priv_in_hull(vertices, x) || priv_point_near_hull(vertices, x, tol);
}

/// Whether P contains S, by its vertices (venum, or a polytope without halfspaces) or by its rows.
bool priv_contains_by_form(const Polytope &P, const ContSet &S, bool venum, bool polymax,
                           double tol) {
    // 1. in 1D a set is its two bounds
    if (P.dim() == 1) {
        return aux_contains_hull(P, S, tol);
    }
    // 2. by the vertices of P, where the form or the method says so
    const Polytope *vertex_set = aux_vertex_polytope(S);
    const std::optional<bool> decided =
        aux_decided_by_vertices(P, S, vertex_set, venum || (!polymax && !P.is_h_rep()), tol);
    // 3. the answer, if the vertices gave one
    if (decided) {
        return *decided;
    }
    // 4. else by the rows of P
    const Polytope::Constraints C = P.constraints();
    // 5. the points of a vertex set, or at a distance the corners, decide exactly as points
    if (const std::optional<Tensor> points = aux_points_of(vertex_set, S, tol)) {
        return aux_all(priv_flags_in_halfspaces(C, *points, tol));
    }
    // 6. the support function of any other set
    return aux_set_in_halfspaces(C, S, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

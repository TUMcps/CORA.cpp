// priv_contains_solver - containment in a polytope on the routes no theorem covers
//
// Vertices decide with a program: a point of a vertex polytope is one of its vertices up to tol or
// a convex combination of them. A set is held by its support function along every row (an equality
// both ways), at the rounding of that support function; a polytope with vertices counts as its
// points, and in one dimension a set is its two bounds. No true here is a proof; halfspaces
// against points, zonotopes, polynomial zonotopes and intervals at tolerance 0 are in contains.
//
// Syntax:
//           res = priv_point_in_vertices(vertices, n, x, tol);
//           res = priv_contains_by_form(P, S, method, tol);
//
// Inputs:
//           vertices - the vertices of a polytope of dimension n, as rows
//           x - a point of dimension n
//           P - a single polytope
//           S - a set of the dimension of P with a support function
//           method - "exact", "exact:venum", "exact:polymax" or "approx"
//           tol - how far the point or the set may lie outside, absolute
//
// Outputs:
//           res - true if the point or the set is in the polytope, by the solver's or the rounded
//             answer
//
// See also: Polytope::contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Viktor Kotsev, Adrian Kulmburg, Mark Wetzlinger, Tobias Ladner
// CORA.cpp only: the routes of CORA's polytope contains_ without a proof, apart from the proven
// CORA.cpp: coracpp/polytope/contains_solver

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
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

} // namespace


// ===========================================  MAIN  =========================================== //

/// Whether the point x is in the convex hull of the vertices of a single polytope: a vertex up to
/// tol, or a convex combination of them.
bool priv_point_in_vertices(const Rows &vertices, int64_t n, const Row &x, double tol) {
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

/// Whether P contains S, by the form of P ('exact'), its vertices ('exact:venum') or its rows
/// ('exact:polymax').
bool priv_contains_by_form(const Polytope &P, const ContSet &S, const std::string &method,
                           double tol) {
    // in 1D a set is its two bounds
    if (P.dim() == 1) {
        return aux_contains_hull(P, S, tol);
    }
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
        return aux_all(priv_flags_in_halfspaces(C, vertex_set->V(), tol));
    }
    return aux_set_in_halfspaces(C, S, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

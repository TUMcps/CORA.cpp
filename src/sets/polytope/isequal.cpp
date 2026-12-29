// isequal - whether a polytope equals a set or a point
//
// A different dimension is false. R^n equals only R^n. Two halfspace sets are equal if every row of
// one is a row of the other or follows from its rows, up to tol (priv_contains_rows); while the
// programs are checked and at tol 0, true is a proof. In one dimension the bounds decide, two
// vertex sets are equal if their extreme vertices agree up to order; a halfspace and a vertex set
// by their rows too, else, as for any other set, each must contain the other. A point is equal to a
// set that is that point. Not a batch.
//
// Syntax:
//           res = P.isequal(S);
//           res = P.isequal(S, tol);
//           res = P.isequal(C, tol);
//           res = P.isequal(p, tol);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           S - polytope of dimension n
//           C - any other set of dimension n: an interval, a zonotope, a constrained zonotope, a
//             bundle, the empty set, R^n
//           p - point (n)
//           tol - as within_tol (vertex sets: at least 1e-9); optional, default: repository
//
// Outputs:
//           res - whether both describe the same set
//
// See also: Polytope::contains, Polytope::compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "global/format.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Comparisons of vertices -------------------------------------------------------------------------

/// Whether the columns of M1 and M2 (n x k each) agree up to order: each column of M1 takes the
/// first unused column of M2 that equals it up to tol.
bool aux_same_columns(const Rows &M1, const Rows &M2, double tol) {
    if (M1.size() != M2.size()) {
        return false;
    }
    std::vector<bool> used(M2.size(), false);
    for (const Row &a : M1) {
        bool found = false;
        for (std::size_t j = 0; j < M2.size() && !found; ++j) {
            bool equal = !used[j];
            for (std::size_t i = 0; equal && i < a.size(); ++i) {
                equal = within_tol(a[i], M2[j][i], tol);
            }
            if (equal) {
                found = used[j] = true;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

/// The bounds of a one-dimensional set as its vertices (a point once), -Inf and Inf included.
Row aux_bounds_1d(const Polytope &P) {
    Row v;
    for (const Row &p : priv_polytope_vertices(P)) {
        v.push_back(p[0]);
    }
    return v;
}

/// Whether the one-dimensional vertex lists agree: infinite ends equal.
bool aux_equal_1d(const Row &v1, const Row &v2, double tol) {
    const auto infinite = [](const Row &v) {
        return std::any_of(v.begin(), v.end(), [](double x) { return std::isinf(x); });
    };
    if (infinite(v1) != infinite(v2) || v1.size() != v2.size()) {
        return false;
    }
    if (infinite(v1)) {
        return v1 == v2;
    }
    Rows a, b;
    for (const double x : v1) {
        a.push_back({x});
    }
    for (const double x : v2) {
        b.push_back({x});
    }
    return aux_same_columns(a, b, tol);
}


// Steps -------------------------------------------------------------------------------------------

/// Whether two polytopes are equal where R^n decides: R^n is equal to R^n only; nothing for the
/// others.
std::optional<bool> aux_fullspace_cases(const Polytope &P, const Polytope &S) {
    if (priv_is_fullspace(P)) {
        return priv_is_fullspace(S);
    }
    if (priv_is_fullspace(S)) {
        return false;
    }
    return std::nullopt;
}

/// Whether the rows of each of the two polytopes follow from those of the other.
bool aux_equal_rows(const Polytope &P, const Polytope &S, double tol) {
    const HostH H = priv_host_h(P.constraints()), G = priv_host_h(S.constraints());
    return priv_contains_rows(H, G, tol) && priv_contains_rows(G, H, tol);
}

/// Whether two polytopes, none of them R^n, are equal: by their rows if both have halfspaces, a
/// line by its bounds, two vertex sets by their extreme vertices up to order, else by the rows or
/// by containment.
bool aux_equal_general(const Polytope &P, const Polytope &S, double tol) {
    if (P.is_h_rep() && S.is_h_rep()) {
        return aux_equal_rows(P, S, tol);
    }
    if (P.dim() == 1) {
        return aux_equal_1d(aux_bounds_1d(P), aux_bounds_1d(S), tol);
    }
    if (P.is_v_rep() && S.is_v_rep()) {
        // never closer than the merging of the vertices itself resolves
        return aux_same_columns(priv_polytope_vertices(P), priv_polytope_vertices(S),
                                std::max(tol, numerics::kPolytopeVertexMerge));
    }
    return aux_equal_rows(P, S, tol) ||
           (P.contains(S, "exact", tol) && S.contains(P, "exact", tol));
}

/// Whether the polytope equals a set of the same kind where that decides it: a polytope by its
/// own test, the empty set and the full space by what the polytope represents; nothing for the
/// others.
std::optional<bool> aux_by_kind(const Polytope &P, const ContSet &S, double tol) {
    switch (S.class_id()) {
    case ClassId::polytope:
        return P.isequal(static_cast<const Polytope &>(S), tol);
    case ClassId::empty_set:
        return P.representsa("emptySet", tol);
    case ClassId::fullspace:
        return P.representsa("fullspace", tol);
    default:
        return std::nullopt;
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &like, const Polytope &S) {
    check_tol(tol_arg, like.dtype());
    if (!(like.ndim() == 2 && (S.is_h_rep() ? S.A() : S.V()).ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports single polytopes, not a batch"));
    }
}

/// Raises if the inputs of Polytope::isequal are wrong.
void aux_check_inputs(const Polytope &self, const Tol &tol_arg, const Tensor &like,
                      const Tensor &p) {
    check_tol(tol_arg, like.dtype());
    if (!(p.defined() && is_vector(p, self.dim()) && p.ndim() == 1 && like.ndim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch, "a point must be a vector (" +
                                                 std::to_string(self.dim()) +
                                                 ") and the polytope single");
    }
}

/// Raises if the inputs of Polytope::isequal with a set are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &like) {
    check_tol(tol_arg, like.dtype());
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single polytope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Polytopes ---------------------------------------------------------------------------------------

bool Polytope::isequal(const Polytope &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, is_h_rep() ? A_ : V_, S);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype());
    // 2. another dimension
    if (S.dim() != dim()) {
        return false;
    }
    // 3. R^n is equal to R^n only
    const std::optional<bool> fullspace = aux_fullspace_cases(*this, S);
    // 4. the answer, if R^n decides it
    if (fullspace) {
        return *fullspace;
    }
    // 5. else by the rows or the vertices
    return aux_equal_general(*this, S, tol);
}


// Points and other sets ---------------------------------------------------------------------------

bool Polytope::isequal(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, is_h_rep() ? A_ : V_, p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype());
    // 2. the set is that point: one vertex, equal up to tol
    if (!representsa("point", tol)) {
        return false;
    }
    // 3. its vertices
    const Rows vertices = priv_polytope_vertices(*this);
    // 4. the point
    const Row x = p.data();
    // 5. every vertex is the point
    return std::all_of(vertices.begin(), vertices.end(), [&](const Row &v) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (!within_tol(v[i], x[i], tol)) {
                return false;
            }
        }
        return true;
    });
}

bool Polytope::isequal(const ContSet &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, is_h_rep() ? A_ : V_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, (is_h_rep() ? A_ : V_).dtype());
    // 2. the sets of the same dimension
    if (S.dim() != dim()) {
        return false;
    }
    // 3. a polytope, the empty set and the full space decide by themselves
    const std::optional<bool> by_kind = aux_by_kind(*this, S, tol);
    // 4. the answer, if there is one
    if (by_kind) {
        return *by_kind;
    }
    // 5. a set of lower precedence decides itself
    if (precedence(S.class_id()) < precedence(class_id())) {
        return cora::sets::isequal(S, *this, tol);
    }
    // 6. else by containment both ways
    return contains(S, "exact", tol) && less_equal(S, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// isequal - whether a polytope equals a set or a point
//
// A different dimension is false. R^n equals only R^n. In one dimension the vertices decide. Two
// vertex sets are equal if their extreme vertices agree up to order. Two full-dimensional sets are
// equal if every non-redundant row of one is a row of the other (the rows normalized to unit
// length); otherwise, and for any other set, each set must contain the other. A point is equal to a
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   26-December-2026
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
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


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

// Full-dimensional sets by their rows -------------------------------------------------------------

/// The rows [a, b] of the inequalities of H with unit normals.
Rows aux_unit_rows(HostH H) {
    priv_normalize_rows(H);
    auto [A, b] = priv_equality_to_inequality(H);
    Rows rows;
    for (std::size_t i = 0; i < A.size(); ++i) {
        Row row = A[i];
        row.push_back(b[i]);
        rows.push_back(row);
    }
    return rows;
}

/// Whether row j of the rows [a, b] is not implied by the others:
/// the others reach beyond b_j along a_j.
bool aux_nonredundant(const Rows &rows, std::size_t j, double tol) {
    HostH others;
    others.n = int64_t(rows[j].size()) - 1;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (i == j) {
            continue;
        }
        others.A.emplace_back(rows[i].begin(), rows[i].end() - 1);
        others.b.push_back(rows[i].back());
    }
    const Row direction(rows[j].begin(), rows[j].end() - 1);
    const Support s = priv_support(others, direction, true);
    const double reach = s.status == Support::Status::infeasible ? -kInf : s.value;
    return reach > rows[j].back() && !within_tol(reach, rows[j].back(), tol);
}

/// The rows without the repeats of an earlier row: a copy would make each of the two redundant.
Rows aux_without_repeats(const Rows &rows, double tol) {
    Rows out;
    for (const Row &row : rows) {
        const bool seen = std::any_of(out.begin(), out.end(), [&](const Row &r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
                if (!within_tol(r[k], row[k], tol)) {
                    return false;
                }
            }
            return true;
        });
        if (!seen) {
            out.push_back(row);
        }
    }
    return out;
}

/// Whether every row of `rows` that no row of `other` repeats is redundant in `rows`.
bool aux_rows_covered(const Rows &rows, const Rows &other, double tol) {
    for (std::size_t j = 0; j < rows.size(); ++j) {
        const bool found = std::any_of(other.begin(), other.end(), [&](const Row &r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
                if (!within_tol(r[k], rows[j][k], tol)) {
                    return false;
                }
            }
            return true;
        });
        if (!found && aux_nonredundant(rows, j, tol)) {
            return false;
        }
    }
    return true;
}

/// Equality of two full-dimensional sets by their non-redundant rows.
bool aux_equal_rows(const Polytope &P, const Polytope &S, double tol) {
    const Rows rows_P = aux_without_repeats(aux_unit_rows(priv_host_h(P.constraints())), tol);
    const Rows rows_S = aux_without_repeats(aux_unit_rows(priv_host_h(S.constraints())), tol);
    return aux_rows_covered(rows_P, rows_S, tol) && aux_rows_covered(rows_S, rows_P, tol);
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

/// Whether two polytopes of dimension 2 and more, none of them R^n, are equal: two vertex sets by
/// their extreme vertices up to order, else by their rows if full-dimensional, else by containment.
bool aux_equal_general(const Polytope &P, const Polytope &S, double tol) {
    if (P.is_v_rep() && S.is_v_rep()) {
        // never closer than the merging of the vertices itself resolves
        return aux_same_columns(priv_polytope_vertices(P), priv_polytope_vertices(S),
                                std::max(tol, numerics::kPolytopeVertexMerge));
    }
    const bool full = priv_polytope_full_dim_tolerance(P),
               full_S = priv_polytope_full_dim_tolerance(S);
    if (full != full_S) {
        return false;
    }
    if (full) {
        return aux_equal_rows(P, S, tol);
    }
    return P.contains(S, "exact", tol) && S.contains(P, "exact", tol);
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
    // 5. in 1D by the bounds
    if (dim() == 1) {
        return aux_equal_1d(aux_bounds_1d(*this), aux_bounds_1d(S), tol);
    }
    // 6. else by the vertices or the rows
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

// priv_project - the projection and the Minkowski sum of halfspace polytopes, on the host
//
// The projection eliminates the other coordinates one by one (Fourier-Motzkin), normalizing and
// compacting the rows after every step. The sum of two sets is
// the projection of their product: s = x + y with x in the first set and y in the second.
//
// Syntax:
//           auto Hp = priv_project_h(H, dims);
//           auto Hs = priv_plus_h(H1, H2);
//
// Inputs:
//           H - a single polytope in halfspace form
//           H1 - a single polytope in halfspace form
//           H2 - a single polytope in halfspace form, of the dimension of H1
//           dims - the coordinates to keep (0-based, in the order of the result)
//
// Outputs:
//           Hp - the projection of H, or none if the set is empty
//           Hs - the sum of H1 and H2, or none if the set is empty
//
// See also: priv_compact, Polytope::project, Polytope::plus

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Viktor Kotsev
// CORA: contSet/@polytope/project.m
// CORA: contSet/@polytope/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Elimination -------------------------------------------------------------------------------------

/// The row without its entry j.
Row aux_without(const Row &row, std::size_t j) {
    Row out = row;
    out.erase(out.begin() + std::ptrdiff_t(j));
    return out;
}

/// One Fourier-Motzkin step: the rows with column j eliminated: rows without the coordinate stay,
/// and every pair of a row that bounds it from below and one from above gives the row without it.
void aux_eliminate(Rows &A, Row &b, std::size_t j) {
    std::vector<std::size_t> zero, negative, positive;
    for (std::size_t i = 0; i < A.size(); ++i) {
        (A[i][j] == 0.0 ? zero : A[i][j] < 0.0 ? negative : positive).push_back(i);
    }
    Rows rows;
    Row offsets;
    for (const std::size_t i : zero) {
        rows.push_back(aux_without(A[i], j));
        offsets.push_back(b[i]);
    }
    // the pair (n, p): the positive multiple of n by A(p, j) plus that of p by -A(n, j)
    for (const std::size_t n : negative) {
        for (const std::size_t p : positive) {
            Row row(A[n].size());
            for (std::size_t k = 0; k < row.size(); ++k) {
                row[k] = A[p][j] * A[n][k] - A[n][j] * A[p][k];
            }
            rows.push_back(aux_without(row, j));
            offsets.push_back(A[p][j] * b[n] - A[n][j] * b[p]);
        }
    }
    A = rows;
    b = offsets;
}

/// The columns 0, ..., n - 1.
std::vector<int64_t> aux_identity(int64_t n) {
    std::vector<int64_t> columns(static_cast<std::size_t>(n));
    std::iota(columns.begin(), columns.end(), int64_t{0});
    return columns;
}

/// Eliminates the columns of `columns` that are not in dims, one by one, normalizing and compacting
/// the rows after each step (the result of an empty step is empty); true if the set is empty.
bool aux_eliminate_others(Rows &A, Row &b, std::vector<int64_t> &columns, int64_t n,
                          const std::vector<int64_t> &dims) {
    bool minimal = false;
    for (int64_t d = 0; d < n; ++d) {
        if (std::find(dims.begin(), dims.end(), d) != dims.end()) {
            continue;
        }
        const auto position = std::find(columns.begin(), columns.end(), d);
        aux_eliminate(A, b, std::size_t(position - columns.begin()));
        columns.erase(position);
        // keep the rows few: normalize and compact
        HostH step{int64_t(columns.size()), A, b, {}, {}};
        priv_normalize_rows(step);
        if (priv_compact_all(step, numerics::kPolytopeProject, minimal)) {
            return true;
        }
        A = step.A;
        b = step.b;
    }
    return false;
}

/// The rows A (columns in the order of `columns`) with the column of coordinate c at its place in
/// dims.
HostH aux_arrange(const Rows &A, const Row &b, const std::vector<int64_t> &columns,
                  const std::vector<int64_t> &dims) {
    HostH out{int64_t(dims.size()), Rows(A.size(), Row(dims.size())), b, {}, {}};
    for (std::size_t k = 0; k < columns.size(); ++k) {
        const auto place =
            std::size_t(std::find(dims.begin(), dims.end(), columns[k]) - dims.begin());
        for (std::size_t i = 0; i < A.size(); ++i) {
            out.A[i][place] = A[i][k];
        }
    }
    return out;
}

/// The rows of (s, x) of n coordinates each: s - x in the second set, x in the first.
Rows aux_join_rows(const Rows &first, const Rows &second, std::size_t n) {
    Rows rows;
    for (const Row &a : second) {
        Row row(a);
        for (const double x : a) {
            row.push_back(-x);
        }
        rows.push_back(row);
    }
    for (const Row &a : first) {
        Row row(n, 0.0);
        row.insert(row.end(), a.begin(), a.end());
        rows.push_back(row);
    }
    return rows;
}

/// The product of both sets in (s, x): s - x in the second set, x in the first.
HostH aux_sum_product(const HostH &H1, const HostH &H2) {
    const std::size_t n = std::size_t(H1.n);
    HostH both{2 * H1.n, aux_join_rows(H1.A, H2.A, n), H2.b, aux_join_rows(H1.Ae, H2.Ae, n), H2.be};
    both.b.insert(both.b.end(), H1.b.begin(), H1.b.end());
    both.be.insert(both.be.end(), H1.be.begin(), H1.be.end());
    return both;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<HostH> priv_project_h(HostH H, const std::vector<int64_t> &dims) {
    // 1. the rows normalized, for the compaction
    priv_normalize_rows(H);
    // 2. whether the compaction is minimal, set by it
    bool minimal = false;
    // 3. the compaction finds the empty set; a set that is not found empty is projected
    if (priv_compact_all(H, numerics::kPolytopeProject, minimal)) {
        return std::nullopt;
    }
    // 4. the equalities as pairs of inequalities
    auto [A, b] = priv_equality_to_inequality(H);
    // 5. the columns that are still there, in increasing order
    std::vector<int64_t> columns = aux_identity(H.n);
    // 6. the columns that do not stay go one by one
    if (aux_eliminate_others(A, b, columns, H.n, dims)) {
        return std::nullopt;
    }
    // 7. the column of the k-th smallest coordinate goes to its place in dims
    return aux_arrange(A, b, columns, dims);
}


// The sum -----------------------------------------------------------------------------------------

std::optional<HostH> priv_plus_h(const HostH &H1, const HostH &H2) {
    // 1. the product of both sets in (s, x), the rows of s - x in the second set and x in the first
    const HostH both = aux_sum_product(H1, H2);
    // 2. the coordinates s of the sum
    const std::vector<int64_t> keep = aux_identity(H1.n);
    // 3. projected onto s
    return priv_project_h(both, keep);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

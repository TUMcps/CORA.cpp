// priv_compact_rows - the compactions of a polytope's rows that keep the set
//
// Equalities as two inequalities (the same set), rows zero up to eps dropped (an outer set; empty
// only where an exactly zero row has no solution) and exactly opposite rows made one equality (the
// same set). The bit-exact oracle test certifies the three against CORALean.
//
// Syntax:
//           auto [A, b] = priv_equality_to_inequality(H);
//           bool empty = priv_compact_zeros(H, tol);
//           priv_compact_to_equality(H);
//
// Inputs:
//           H - a single polytope in halfspace form
//           tol - zeros: how close to 0 a zero row's offset counts as 0; toEquality: how exact
//                 opposite rows are (default: exactly)
//
// Outputs:
//           A - the inequalities of H, then the equalities as both
//           b - their offsets
//           empty - whether a zero row has no solution (H is then cleared)
//
// See also: priv_compact, Polytope::compact

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/private/priv_equalityToInequality.m
// CORA: contSet/@polytope/private/priv_compact_zeros.m
// CORA: contSet/@polytope/private/priv_compact_toEquality.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The row with every sign changed.
Row aux_negated(const Row &row) {
    Row out = row;
    for (double &a : out) {
        a = -a;
    }
    return out;
}

/// Whether the row is zero up to eps in every entry.
bool aux_zero_row(const Row &a) {
    return std::all_of(a.begin(), a.end(),
                       [](double x) { return within_tol(x, 0.0, machine_eps()); });
}

/// Whether every entry of the row is exactly zero.
bool aux_exact_zero_row(const Row &a) {
    return std::all_of(a.begin(), a.end(), [](double x) { return x == 0.0; });
}

/// Whether an exactly zero row has no solution: 0 <= b with b < 0, or 0 = be with be != 0, the
/// offset not within tol of 0; a row that is zero only up to eps proves nothing.
bool aux_zero_row_infeasible(const HostH &H, double tol) {
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        if (aux_exact_zero_row(H.A[i]) && H.b[i] < 0.0 && !within_tol(H.b[i], 0.0, tol)) {
            return true;
        }
    }
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        if (aux_exact_zero_row(H.Ae[i]) && H.be[i] != 0.0 && !within_tol(H.be[i], 0.0, tol)) {
            return true;
        }
    }
    return false;
}

/// Removes the zero rows (and their offsets).
void aux_remove_zero_rows(Rows &A, Row &b) {
    std::vector<bool> keep(A.size(), true);
    bool any_zero = false;
    for (std::size_t i = 0; i < A.size(); ++i) {
        if (aux_zero_row(A[i])) {
            keep[i] = false;
            any_zero = true;
        }
    }
    if (any_zero) {
        A = priv_select(A, keep);
        b = priv_select(b, keep);
    }
}

/// The rows with their offsets appended: a x <= c as (a, c).
Rows aux_join_offsets(const Rows &A, const Row &b) {
    Rows joined(A.size());
    for (std::size_t i = 0; i < A.size(); ++i) {
        joined[i] = A[i];
        joined[i].push_back(b[i]);
    }
    return joined;
}

/// Marks the rows whose (a, c) is the negative of row i, exactly (tol = 0) or up to tol; whether
/// there is one.
bool aux_mark_partners(const Rows &joined, std::vector<bool> &moved, std::size_t i, double tol) {
    bool any_inverted = false;
    for (std::size_t j = 0; j < joined.size(); ++j) {
        bool inverted = true;
        for (std::size_t k = 0; k < joined[i].size(); ++k) {
            const bool opposite = tol == 0.0 ? joined[j][k] == -joined[i][k]
                                             : within_tol(joined[j][k] + joined[i][k], 0.0, tol);
            if (!opposite) {
                inverted = false;
            }
        }
        if (inverted) {
            moved[j] = true;
            any_inverted = true;
        }
    }
    return any_inverted;
}

/// Removes the rows marked in `moved` from the inequalities.
void aux_remove_moved(HostH &H, const std::vector<bool> &moved) {
    std::vector<bool> keep(moved.size());
    for (std::size_t i = 0; i < moved.size(); ++i) {
        keep[i] = !moved[i];
    }
    H.A = priv_select(H.A, keep);
    H.b = priv_select(H.b, keep);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Equalities as inequalities ----------------------------------------------------------------------

std::pair<Rows, Row> priv_equality_to_inequality(const HostH &H) {
    // 1. the inequalities
    Rows A = H.A;
    Row b = H.b;
    // 2. each equality as a x <= b
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        A.push_back(H.Ae[i]);
        b.push_back(H.be[i]);
    }
    // 3. and as -a x <= -b
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        A.push_back(aux_negated(H.Ae[i]));
        b.push_back(-H.be[i]);
    }
    // 4. the rows and offsets
    return {A, b};
}


// Zero rows and opposite pairs --------------------------------------------------------------------

bool priv_compact_zeros(HostH &H, double tol) {
    // 1. 0 <= b with b < 0, or 0 = be with be != 0, has no solution: the set is empty
    if (aux_zero_row_infeasible(H, tol)) {
        priv_clear(H);
        return true;
    }
    // 2. the inequalities 0 <= b go
    aux_remove_zero_rows(H.A, H.b);
    // 3. the equalities 0 = 0 go
    aux_remove_zero_rows(H.Ae, H.be);
    // 4. the set is not empty
    return false;
}

void priv_compact_to_equality(HostH &H, double tol) {
    // 1. the rows with their offsets, a x <= c as (a, c)
    const Rows joined = aux_join_offsets(H.A, H.b);
    // 2. which rows became equalities or are the partner of one
    std::vector<bool> moved(H.A.size(), false);
    // 3. a row with a partner of opposite sign becomes an equality, the partner goes
    for (std::size_t i = 0; i < moved.size(); ++i) {
        if (!moved[i] && aux_mark_partners(joined, moved, i, tol)) {
            moved[i] = true;
            H.Ae.push_back(H.A[i]);
            H.be.push_back(H.b[i]);
        }
    }
    // 4. the rows that became equalities are no inequalities any more
    aux_remove_moved(H, moved);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// priv_contains_rows - whether the rows of a polytope follow from the rows of another
//
// Every inequality of S (an equality as two) must follow from the rows of P: the largest value over
// P is at most its offset. At a positive tolerance both sets are compared by their unit rows, the
// value may agree with the offset up to the tolerance, and a row that P has up to the tolerance
// needs no program: over an unbounded P the rounding of a normal would make its value infinite.
// While the programs are checked (linprog_checked) and without a tolerance, true is a proof.
//
// Syntax:
//           bool res = priv_contains_rows(S, P, tol);
//
// Inputs:
//           S - the polytope that is to contain the other, in halfspace form on the host
//           P - the other polytope, of the dimension of S
//           tol - as within_tol; 0: exact
//
// Outputs:
//           res - whether P lies in S; false refutes nothing
//
// See also: Polytope::contains, Polytope::isequal, priv_row_follows

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/isequal.m
// CORA: contSet/@polytope/le.m
// CORALean: Global/LinProg/Certify/Operations/ContainedCertified.lean, RowFollows.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/within_tol.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The rows that are compared: without a row a'x <= Inf, of length one at a positive tolerance.
HostH aux_compared(HostH H, double tol) {
    std::vector<bool> kept;
    for (const double b : H.b) {
        kept.push_back(b != kInf);
    }
    H.A = priv_select(H.A, kept);
    H.b = priv_select(H.b, kept);
    if (tol > 0) {
        priv_normalize_rows(H);
    }
    return H;
}

/// Whether one of the rows is a'x <= b up to tol, entry by entry.
bool aux_has_row(const Rows &A, const Row &offsets, const Row &a, double b, double tol) {
    for (std::size_t k = 0; k < A.size(); ++k) {
        if (within_tol(offsets[k], b, tol) &&
            std::equal(a.begin(), a.end(), A[k].begin(), A[k].end(),
                       [tol](double x, double y) { return within_tol(y, x, tol); })) {
            return true;
        }
    }
    return false;
}

/// Whether the largest value of a'x over H is at most b, up to a positive tol.
bool aux_follows(const HostH &H, const Row &a, double b, double tol) {
    const Support s = priv_support(H, a, true);
    if (s.status == Support::Status::infeasible) {
        return true;
    }
    return s.status == Support::Status::optimal &&
           (s.value <= b || (tol > 0 && within_tol(s.value, b, tol)));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_contains_rows(const HostH &S, const HostH &P, double tol) {
    // 1. the rows that are compared, those of S and of P with the equalities as two
    const HostH inner = aux_compared(P, tol);
    const auto [A, b] = priv_equality_to_inequality(aux_compared(S, tol));
    const auto [inner_A, inner_b] = priv_equality_to_inequality(inner);
    // 2. every row of S is one of P or follows from P
    for (std::size_t i = 0; i < A.size(); ++i) {
        if (!(tol > 0 && aux_has_row(inner_A, inner_b, A[i], b[i], tol)) &&
            !aux_follows(inner, A[i], b[i], tol)) {
            return false;
        }
    }
    // 3. so P lies in S
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

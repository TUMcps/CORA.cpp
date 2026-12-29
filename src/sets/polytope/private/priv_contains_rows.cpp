// priv_contains_rows - whether the rows of a polytope follow from the rows of another
//
// Every inequality of S (an equality as two) must follow from the rows of P: the largest value over
// P is at most its offset. At a positive tolerance the value may exceed the offset by the
// tolerance, and a row that P has up to the tolerance needs no program: over an unbounded P the
// rounding of a normal would make its value infinite. Rows are compared over the rationals, each in
// the units of its largest coefficient, the offsets also relative to the smaller of the two. While
// the programs are checked (linprog_checked), true is a proof: every point of P holds the rows of
// S, up to the tolerance.
//
// Syntax:
//           bool res = priv_contains_rows(S, P, tol);
//
// Inputs:
//           S - the polytope that is to contain the other, in halfspace form on the host
//           P - the other polytope, of the dimension of S
//           tol - of a coefficient and an offset of a row whose largest coefficient is 1; 0: exact
//
// Outputs:
//           res - whether P lies in S; false refutes nothing
//
// See also: Polytope::contains, Polytope::isequal, priv_row_follows

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/isequal.m
// CORA: contSet/@polytope/le.m
// CORALean: Global/LinProg/Certify/Operations/ContainedCertified.lean, RowFollows.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/exact_rational.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The rows without those a'x <= Inf.
HostH aux_finite(HostH H) {
    std::vector<bool> kept;
    for (const double b : H.b) {
        kept.push_back(b != kInf);
    }
    H.A = priv_select(H.A, kept);
    H.b = priv_select(H.b, kept);
    return H;
}

/// The largest magnitude of the coefficients.
double aux_size(const Row &a) {
    double size = 0.0;
    for (const double v : a) {
        size = std::max(size, std::abs(v));
    }
    return size;
}

/// Whether |x m' - y m| <= tol limit over the rationals, first by doubles with room for their
/// rounding errors.
bool aux_near(double x, double my, double y, double mx, double tol, const Q &limit) {
    const double fast = std::abs(x * my - y * mx), size = std::abs(x * my) + std::abs(y * mx);
    if (fast > (tol * limit.rat_up() + size * 0x1p-48) * (1.0 + 0x1p-48)) {
        return false;
    }
    const Q d = Q::from_double(x) * Q::from_double(my) - Q::from_double(y) * Q::from_double(mx);
    return (d.sign() < 0 ? -d : d) <= Q::from_double(tol) * limit;
}

/// Whether one of the rows (A, offsets) is a'x <= b up to tol, entry by entry.
bool aux_has_row(const Rows &A, const Row &offsets, const Row &a, double b, double tol) {
    const double m = aux_size(a);
    for (std::size_t k = 0; m > 0.0 && k < A.size(); ++k) {
        const double mk = aux_size(A[k]);
        if (mk == 0.0) {
            continue;
        }
        // in the units of both rows, the offsets also relative to the smaller one
        const Q unit = Q::from_double(m) * Q::from_double(mk);
        const Q mine = Q::from_double(std::abs(b)) * Q::from_double(mk);
        const Q other = Q::from_double(std::abs(offsets[k])) * Q::from_double(m);
        if (aux_near(b, mk, offsets[k], m, tol, std::max(unit, std::min(mine, other))) &&
            std::equal(a.begin(), a.end(), A[k].begin(), A[k].end(),
                       [&](double x, double y) { return aux_near(x, mk, y, m, tol, unit); })) {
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
    if (s.status != Support::Status::optimal) {
        return false;
    }
    if (s.value <= b || !(tol > 0) || !std::isfinite(s.value) || !std::isfinite(b)) {
        return s.value <= b;
    }
    // the excess over the rationals, in the units of the row
    const double limit = std::max(aux_size(a), std::min(std::abs(s.value), std::abs(b)));
    return Q::from_double(s.value) - Q::from_double(b) <=
           Q::from_double(tol) * Q::from_double(limit);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_contains_rows(const HostH &S, const HostH &P, double tol) {
    // 1. the rows that are compared, those of S and of P with the equalities as two
    const HostH inner = aux_finite(P);
    const auto [A, b] = priv_equality_to_inequality(aux_finite(S));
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

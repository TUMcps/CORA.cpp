// priv_points_hold - whether points hold the rows of a polytope, in exact arithmetic
//
// A row a'x <= b counts in the units of its largest coefficient |a|: it holds at p if a'p - b is at
// most tol (max(|a|, |b|) + |a| sum_j |p_j|), an equality both ways. What the double sum decides
// with its rounding error to spare is not summed again.
//
// Syntax:
//           bool res = priv_points_hold(H, points, tol);
//
// Inputs:
//           H - a single polytope in halfspace form
//           points - the points, n values each
//           tol - the tolerance
//
// Outputs:
//           res - whether every point holds every row
//
// See also: Polytope::vertices, Polytope::rand_point

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA does not check the points
// CORALean: Global/LinProg/Certify/Operations/RowsPointsCertified.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "global/exact_rational.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;

/// Whether the row a'x <= b (an equality if `both`) holds at p up to tol, exactly.
bool aux_holds_exactly(const Row &a, double b, const Row &p, double tol, bool both) {
    ExactSum excess;
    Q size, sum;
    for (std::size_t j = 0; j < p.size(); ++j) {
        excess.add_product(a[j], p[j]);
        size = std::max(size, Q::from_double(std::abs(a[j])));
        sum = sum + Q::from_double(std::abs(p[j]));
    }
    excess.add(-b);
    // what the tolerance allows
    const Q most = Q::from_double(tol) * (std::max(size, Q::from_double(std::abs(b))) + size * sum);
    const Q e = excess.value();
    return e <= most && (!both || -e <= most);
}

/// The same, by the double sum where its rounding error leaves no doubt.
bool aux_holds(const Row &a, double b, const Row &p, double tol, bool both) {
    double excess = -b, terms = std::abs(b), size = 0.0, sum = 0.0;
    for (std::size_t j = 0; j < p.size(); ++j) {
        excess += a[j] * p[j];
        terms += std::abs(a[j] * p[j]);
        size = std::max(size, std::abs(a[j]));
        sum += std::abs(p[j]);
    }
    // twice the error of the sums, and half of what the tolerance allows
    const double error = 2.0 * double(p.size() + 2) * machine_eps() * terms;
    const double most = 0.5 * tol * (std::max(size, std::abs(b)) + size * sum);
    if ((both ? std::abs(excess) : excess) + error <= most &&
        most < std::numeric_limits<double>::infinity()) {
        return true;
    }
    return std::isfinite(terms) && aux_holds_exactly(a, b, p, tol, both);
}

/// Whether every row holds at p.
bool aux_rows_hold(const Rows &A, const Row &b, const Row &p, double tol, bool both) {
    for (std::size_t i = 0; i < A.size(); ++i) {
        if (!aux_holds(A[i], b[i], p, tol, both)) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_points_hold(const HostH &H, const Rows &points, double tol) {
    // 1. every point holds every inequality and every equality
    return std::all_of(points.begin(), points.end(), [&](const Row &p) {
        return aux_rows_hold(H.A, H.b, p, tol, false) && aux_rows_hold(H.Ae, H.be, p, tol, true);
    });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

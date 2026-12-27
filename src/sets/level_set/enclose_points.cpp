// enclose_points - a level set that encloses points
//
// The zero sublevel set of a polynomial that is nonpositive at every point and as close to 0 as
// possible, found by linear programs. "multiple" (default): every monomial up to the order, the
// coefficients sum to 1 or -1, intersected with the box of the points. "single": one constraint
// whose top degree terms have positive coefficients (the order made even, at least 2).
//
// Syntax:
//           LevelSet ls = LevelSet::enclose_points(points);
//           LevelSet ls = LevelSet::enclose_points(points, method);
//           LevelSet ls = LevelSet::enclose_points(points, method, order);
//
// Inputs:
//           points - the points (N, n), one per row
//           method - the polynomial that is fitted, optional:
//             "multiple" (default)   all monomials, the box of the points added
//             "single"               one constraint with positive top degree terms
//           order - the degree of the polynomial, at least 1; optional, default 4
//
// Outputs:
//           ls - a level set that holds the points up to the accuracy of the linear program
//
// See also: PolyZonotope::level_set, Interval::enclose_points
//
// References:
//    [1] A. A. Ahmadi, P. A. Parrilo. "Sum of squares certificates for stability of planar,
//        homogeneous, and switched systems", IEEE Transactions on Automatic Control, 2017.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "sets/level_set/private/priv_fit.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points, their mean and their bounds, on the host.
struct Cloud {
    std::vector<double> points, center, lo, hi;
};

/// The cloud of the points (N, n).
Cloud aux_cloud(const Tensor &points) {
    const auto n = std::size_t(points.size(-1));
    Cloud c{points.data(), std::vector<double>(n, 0.0), {}, {}};
    const std::size_t N = c.points.size() / n;
    c.lo.assign(c.points.begin(), c.points.begin() + std::ptrdiff_t(n));
    c.hi = c.lo;
    for (std::size_t i = 0; i < N * n; ++i) {
        const std::size_t d = i % n;
        c.center[d] += c.points[i] / double(N);
        c.lo[d] = std::min(c.lo[d], c.points[i]);
        c.hi[d] = std::max(c.hi[d], c.points[i]);
    }
    return c;
}

/// One constraint, the top degree terms with positive coefficients.
LevelSet aux_single(const Cloud &c, int order) {
    const int n = int(c.center.size()), even = std::max(2, order) / 2 * 2;
    const std::vector<std::vector<int>> E = priv_exponents(n, even);
    std::vector<std::size_t> top;
    for (std::size_t i = 0; i < E.size(); ++i) {
        int degree = 0;
        for (const int e : E[i]) {
            degree += e;
        }
        if (degree == even) {
            top.push_back(i);
        }
    }
    const std::vector<double> D = priv_monomials(c.points, c.center, E);
    const std::vector<double> coeff = priv_fit_positive(D, E.size(), top);
    return {priv_polynomial(coeff, E, c.center), n, CompOp::le};
}

/// The constraint of the normalized program and the two of every side of the box.
LevelSet aux_multiple(const Cloud &c, int order) {
    const int n = int(c.center.size());
    const std::vector<std::vector<int>> E = priv_exponents(n, order);
    const std::vector<double> D = priv_monomials(c.points, c.center, E);
    const std::vector<double> coeff = priv_fit_normalized(D, E.size(), D.size() / E.size());
    std::vector<tensor::Expr> eq = {priv_polynomial(coeff, E, c.center)};
    for (int d = 0; d < n; ++d) {
        const tensor::Expr x = tensor::Expr::var(d);
        eq.push_back(x - c.hi[std::size_t(d)]);
        eq.push_back(c.lo[std::size_t(d)] - x);
    }
    const std::vector<CompOp> ops(eq.size(), CompOp::le);
    return {eq, n, ops};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::enclose_points are wrong.
void aux_check_inputs(const Tensor &points, const std::string &method, int order) {
    if (!(points.ndim() == 2 && points.numel() > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("the points must be a matrix (N, n), N >= 1"));
    }
    if (!(method == "multiple" || method == "single")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'multiple' or 'single', got '" + method + "'");
    }
    if (order < 1) {
        CORA_FAIL(Error::wrong_value, "the order must be at least 1, got " + std::to_string(order));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LevelSet LevelSet::enclose_points(const Tensor &points, const std::string &method, int order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points, method, order);
    }

    // 1. the points about their mean
    const Cloud cloud = aux_cloud(points);
    // 2. the polynomial of the method
    return method == "single" ? aux_single(cloud, order) : aux_multiple(cloud, order);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

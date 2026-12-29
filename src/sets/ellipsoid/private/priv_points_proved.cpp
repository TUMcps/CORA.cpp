// priv_points_proved - points of an ellipsoid that exact arithmetic proves
//
// The point p is near the ellipsoid of q and Q if some w with w' Q w <= 1 has q + Q w near p. The
// solution w = Q^+ (p - q) is computed in doubles from the factor of Q and shortened where w' Q w
// exceeds 1; the check is exact.
//
// Syntax:
//           auto W = priv_point_solutions(E, points);
//           bool res = priv_points_proved(E, points, W);
//
// Inputs:
//           E - a single ellipsoid of dimension n
//           points - the points (N, n)
//           W - for each point the solution, n values
//
// Outputs:
//           res - whether every point is proved near the ellipsoid
//
// See also: Ellipsoid::rand_point

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA does not check the points
// CORALean: ContSet/Ellipsoid/Float/Operations/PointsCertified.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "global/exact_rational.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;

/// The product of the matrix M (n, n) with w, and the value w' M w, exactly.
struct Product {
    std::vector<Q> y;
    Q square;
};
Product aux_product(const std::vector<double> &M, const std::vector<double> &w) {
    const std::size_t n = w.size();
    Product out;
    ExactSum square;
    for (std::size_t i = 0; i < n; ++i) {
        ExactSum row;
        for (std::size_t j = 0; j < n; ++j) {
            row.add_product(M[i * n + j], w[j]);
        }
        row.sign();
        square.add_scaled(row, w[i]);
        out.y.push_back(row.value());
    }
    out.square = square.value();
    return out;
}

/// w shortened to the inside of w' M w <= 1 where it reaches the boundary.
void aux_shorten(const std::vector<double> &M, std::vector<double> &w) {
    // the square in doubles would lose its digits where M is ill-conditioned
    const double square = aux_product(M, w).square.rat_up();
    // far more than the rounding error of the sums, far less than the tolerance of the points
    const double least = 1.0 - kPointsProved / 1024.0;
    if (square > least) {
        for (double &v : w) {
            v *= least / std::sqrt(square);
        }
    }
}

/// The ellipsoid on the host.
struct Host {
    std::vector<double> Q, q;
};

/// Whether w is a point of w' Q w <= 1 with q + Q w near the point p.
bool aux_near(const Host &E, const double *p, const std::vector<double> &w) {
    const Product r = aux_product(E.Q, w);
    if (Q(1) < r.square) {
        return false;
    }
    for (std::size_t i = 0; i < w.size(); ++i) {
        const Q at = Q::from_double(p[i]), size = at.sign() < 0 ? -at : at;
        const Q d = Q::from_double(E.q[i]) + r.y[i] - at;
        // the tolerance, or that share of the coordinate
        if (Q::from_double(kPointsProved) * std::max(Q(1), size) < (d.sign() < 0 ? -d : d)) {
            return false;
        }
    }
    return true;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<double>> priv_point_solutions(const Ellipsoid &E, const Tensor &points) {
    // 1. the pseudo-inverse of the factor G (n, r) of Q = G G', which spans a flat set too
    const Tensor inverse = priv_range_factor(E).pinv();
    // 2. the solutions of Q w = p - q in its range, one per row
    const std::vector<double> all =
        (points - E.q()).matmul(inverse.matrix_transpose()).matmul(inverse).data();
    // 3. the shape matrix on the host
    const std::vector<double> M = E.Q().data();
    // 4. room for a row per point
    const std::size_t n = std::size_t(E.dim());
    std::vector<std::vector<double>> W(n == 0 ? 0 : all.size() / n);
    // 5. each shortened to the inside of the set
    for (std::size_t k = 0; k < W.size(); ++k) {
        const auto at = all.begin() + std::ptrdiff_t(k * n);
        W[k].assign(at, at + std::ptrdiff_t(n));
        aux_shorten(M, W[k]);
    }
    // 6. the solutions
    return W;
}

bool priv_points_proved(const Ellipsoid &E, const Tensor &points,
                        const std::vector<std::vector<double>> &solutions) {
    // 1. the ellipsoid on the host
    const Host H{E.Q().data(), E.q().data()};
    // 2. the points
    const std::vector<double> all = points.data();
    // 3. every point by its solution
    for (std::size_t k = 0; k < solutions.size(); ++k) {
        if (!aux_near(H, &all[k * H.q.size()], solutions[k])) {
            return false;
        }
    }
    // 4. all of them
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

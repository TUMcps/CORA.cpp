// priv_distance - the distances of an ellipsoid to other sets, and the scaling that holds one
//
// The distance to a hyperplane is the signed Euclidean distance. The distance to an ellipsoid or a
// polytope is the least value of the measure (x - q)' Q^+ (x - q) - 1 of the points x of the set
// (negative where they meet). For a polytope it is a projection: with R = Q^(-1/2) the least
// value of |R x - R q|^2 over R P. For an ellipsoid it is a quadratic program over a ball: after
// the diagonalization of S M S, with S = Q1^(1/2) and M = Q2^+, the stationarity condition is a
// monotone equation in the multiplier of the ball, which a bisection solves. The scaling is the
// maximum of a convex quadratic over a ball, by the same condition with the opposite sign. A
// direction in which Q2 is degenerate counts 1 / tol.
//
// Syntax:
//           double d = priv_distance_hyperplane(E, a, beta);
//           double d = priv_distance_ellipsoid(E1, E2);
//           double d = priv_distance_polytope(E, P);
//           double rho = priv_contains_ellipsoid_scaling(E1, E2);
//
// Inputs:
//           E - ellipsoid of dimension n, single and not empty
//           a - normal of the hyperplane (n)
//           beta - offset of the hyperplane
//           E1 - ellipsoid of dimension n, single and not empty
//           E2 - ellipsoid of dimension n, single and not empty
//           P - polytope of dimension n
//
// Outputs:
//           d - the distance: the Euclidean distance of the ellipsoid to the hyperplane, else the
//             least measure of the points of the second set against the ellipsoid
//           rho - the least scaling s^2 such that E1 - q1 scaled by s holds E2 - q1 (Inf if E2 is
//             not in the affine hull of E1)
//
// See also: Ellipsoid::distance, Ellipsoid::contains
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Ellipsoidal toolbox (ET)", CDC 2006, pp. 1498-1503.
//    [2] A. Kulmburg, L. Schaefer, M. Althoff. "Approximability of the containment problem for
//        zonotopes and ellipsotopes", IEEE TAC, 2025.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_distanceHyperplane.m
// CORA: contSet/@ellipsoid/private/priv_distanceEllipsoid.m
// CORA: contSet/@ellipsoid/private/priv_distancePolytope.m
// CORA: contSet/@ellipsoid/private/priv_containsEllipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Regularized shapes ------------------------------------------------------------------------------

/// The shape matrix with the directions beyond the rank given the weight of the tolerance: the
/// power `power` (-1 or -1/2) of V diag(max-free, s_1, ..., s_r, tol, ..., tol) V'.
Tensor aux_regularized_power(const Ellipsoid &E, double power) {
    const std::array<Tensor, 3> usv = E.Q().svd();
    const int64_t n = E.dim(), rank = static_cast<int64_t>(priv_rank(E.Q(), E.tol()).item());
    std::vector<double> values = usv[1].data();
    for (int64_t i = rank; i < n; ++i) {
        values[std::size_t(i)] = E.tol();
    }
    const Tensor scale = Tensor::like(E.Q(), values, {n, 1}).pow(power);
    return usv[0].multiply(scale.matrix_transpose()).matmul(usv[0].matrix_transpose());
}

/// The symmetric square root of the positive semidefinite matrix Q.
Tensor aux_root(const Tensor &Q) {
    const auto eig = Q.eigh();
    return eig.second.multiply(eig.first.maximum(0.0).sqrt().matrix_transpose())
        .matmul(eig.second.matrix_transpose());
}

/// The point q of the ellipsoid as a column (n, 1).
Tensor aux_center(const Ellipsoid &E) { return E.q().reshape({E.dim(), 1}); }


// The quadratic program over a ball ---------------------------------------------------------------

/// The least of sum_i l_i w_i^2 - 2 h_i w_i over |w| <= 1 for l_i > 0: inside if the minimizer
/// h_i / l_i has norm at most 1, else on the sphere where w_i = h_i / (l_i + nu) and nu >= 0 solves
/// the secular equation (which decreases in nu).
double aux_least_on_ball(const std::vector<double> &l, const std::vector<double> &h) {
    // 1. the squared norm of the minimizer h_i / l_i of the unconstrained program
    double inside = 0.0;
    for (std::size_t i = 0; i < l.size(); ++i) {
        inside += h[i] * h[i] / (l[i] * l[i]);
    }
    // 2. the value on the point w_i = h_i / (l_i + nu)
    const auto value = [&](double nu) {
        double v = 0.0;
        for (std::size_t i = 0; i < l.size(); ++i) {
            const double w = h[i] / (l[i] + nu);
            v += l[i] * w * w - 2.0 * h[i] * w;
        }
        return v;
    };
    // 3. inside the ball: the unconstrained minimizer
    if (inside <= 1.0) {
        return value(0.0);
    }
    // 4. on the sphere: the root of the secular equation, by bisection
    const auto secular = [&](double nu) {
        double s = 0.0;
        for (std::size_t i = 0; i < l.size(); ++i) {
            s += h[i] * h[i] / ((l[i] + nu) * (l[i] + nu));
        }
        return s - 1.0;
    };
    double lo = 0.0, hi = 1.0;
    while (secular(hi) > 0.0) {
        hi *= 2.0;
    }
    for (int step = 0; step < 200; ++step) {
        const double mid = 0.5 * (lo + hi);
        (secular(mid) > 0.0 ? lo : hi) = mid;
    }
    return value(0.5 * (lo + hi));
}

/// The greatest of sum_i l_i w_i^2 + 2 h_i w_i over |w| <= 1 (l_i >= 0): on the sphere, where
/// w_i = h_i / (nu - l_i) for nu above the largest l, found by bisection; in the hard case (h
/// vanishes at the largest l) the first of them takes up the rest of the norm.
double aux_greatest_on_ball(const std::vector<double> &l, const std::vector<double> &h) {
    const double top = *std::max_element(l.begin(), l.end());
    const double slack = numerics::kSecularSlack * std::max(1.0, std::abs(top));
    const auto value = [&](const std::vector<double> &w) {
        double v = 0.0;
        for (std::size_t i = 0; i < l.size(); ++i) {
            v += l[i] * w[i] * w[i] + 2.0 * h[i] * w[i];
        }
        return v;
    };
    const auto point = [&](double nu, bool skip_top) {
        std::vector<double> w(l.size(), 0.0);
        for (std::size_t i = 0; i < l.size(); ++i) {
            w[i] = top - l[i] <= slack && skip_top ? 0.0 : h[i] / (nu - l[i]);
        }
        return w;
    };
    const auto norm_sq = [](const std::vector<double> &w) {
        return std::inner_product(w.begin(), w.end(), w.begin(), 0.0);
    };
    // the hard case
    std::size_t first = l.size();
    double top_h = 0.0;
    for (std::size_t i = 0; i < l.size(); ++i) {
        if (top - l[i] <= slack) {
            first = std::min(first, i);
            top_h = std::max(top_h, std::abs(h[i]));
        }
    }
    const double scale = std::sqrt(std::inner_product(h.begin(), h.end(), h.begin(), 0.0));
    if (top_h <= numerics::kSecularSlack * std::max(1.0, scale)) {
        std::vector<double> w = point(top, true);
        if (norm_sq(w) <= 1.0) {
            w[first] = std::sqrt(1.0 - norm_sq(w));
            return value(w);
        }
    }
    // the sphere above the top
    double lo = top, hi = top + std::max(scale, numerics::kTiny);
    for (int step = 0; step < 300; ++step) {
        const double mid = 0.5 * (lo + hi);
        (norm_sq(point(mid, false)) > 1.0 ? lo : hi) = mid;
    }
    return value(point(0.5 * (lo + hi), false));
}


// Programs ----------------------------------------------------------------------------------------

/// The diagonal program: minimize sum_i l_i w_i^2 - 2 h_i w_i + constant over the unit ball.
struct BallProgram {
    /// The eigenvalues l_i.
    std::vector<double> l;
    /// The linear part h_i.
    std::vector<double> h;
    /// The constant.
    double constant;
};

/// The program of the least measure of E1 against E2 in the eigenbasis of S M S, with S the root of
/// the shape of E1, M the regularized inverse of that of E2, and the offset of the centers.
BallProgram aux_distance_program(const Ellipsoid &E1, const Ellipsoid &E2) {
    const Tensor M = aux_regularized_power(E2, -1.0), S = aux_root(E1.Q());
    const Tensor offset = aux_center(E2) - aux_center(E1);
    const auto eig = S.matmul(M).matmul(S).eigh();
    const Tensor h = eig.second.matrix_transpose().matmul(S).matmul(M).matmul(offset);
    return {eig.first.data(), h.data(), offset.matrix_transpose().matmul(M).matmul(offset).item()};
}

/// Whether E2 reaches outside the affine hull of E1 (the generators H, G, the offset of centers).
bool aux_outside_hull(const Tensor &H, const Tensor &G, const Tensor &offset) {
    const int64_t r = H.shape()[1];
    return r < H.shape()[0] && Tensor::concat({H, G, offset}, 1).matrix_rank() > r;
}

/// The greatest squared length of Theta b + theta over the unit ball of b, with E2 in the
/// coordinates of E1: Theta = H^+ G, theta = H^+ offset.
double aux_scaling_in_coordinates(const Tensor &H, const Tensor &G, const Tensor &offset) {
    const Tensor Hp = H.pinv(), theta = Hp.matmul(offset);
    const double constant = theta.matrix_transpose().matmul(theta).item();
    if (G.shape()[1] == 0) {
        return constant;
    }
    const Tensor Theta = Hp.matmul(G);
    const auto eig = Theta.matrix_transpose().matmul(Theta).eigh();
    const Tensor h = eig.second.matrix_transpose().matmul(Theta.matrix_transpose()).matmul(theta);
    return aux_greatest_on_ball(eig.first.data(), h.data()) + constant;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_require_full_dim(const Ellipsoid &E1, const Ellipsoid &E2) {
    // 1. one of the two
    if (!(priv_is_full_dim_tolerance(E1, E1.tol()) || priv_is_full_dim_tolerance(E2, E2.tol()))) {
        CORA_FAIL(Error::degenerate_set,
                  std::string("at least one ellipsoid has to be full-dimensional"));
    }
}

double priv_distance_hyperplane(const Ellipsoid &E, const Tensor &a, double beta) {
    // 1. the distance of the center to the hyperplane against the extent along the normal
    const Tensor column = a.reshape({a.shape().back(), 1});
    const double along = column.matrix_transpose().matmul(aux_center(E)).item();
    const double extent = column.matrix_transpose().matmul(E.Q()).matmul(column).item();
    // 2. the signed distance, scaled to the length of the normal
    return (std::abs(beta - along) - std::sqrt(std::max(0.0, extent))) /
           column.vector_norm(Tensor::Norm::two, -2).item();
}

double priv_distance_ellipsoid(const Ellipsoid &E1, const Ellipsoid &E2) {
    // 1. one of them is full-dimensional
    priv_require_full_dim(E1, E2);
    // 2. the points are taken from the full-dimensional one
    if (!priv_is_full_dim_tolerance(E1, E1.tol())) {
        return priv_distance_ellipsoid(E2, E1);
    }
    // 3. in the eigenbasis of S M S the program is diagonal
    const BallProgram program = aux_distance_program(E1, E2);
    // 4. the least value over the unit ball, minus 1 for the measure
    return aux_least_on_ball(program.l, program.h) + program.constant - 1.0;
}

double priv_distance_polytope(const Ellipsoid &E, const Polytope &P) {
    // 1. a point has no shape: the distance of its center
    if (priv_is_point(E)) {
        return P.distance(E.q()).item();
    }
    // 2. the polytope and the center in the coordinates in which the ellipsoid is a ball
    const Tensor R = aux_regularized_power(E, -0.5);
    const Tensor center = R.matmul(aux_center(E)).reshape({E.dim()});
    // 3. the squared distance of the center, minus 1
    const double d = P.linear_map(R).distance(center).item();
    return d * d - 1.0;
}

double priv_contains_ellipsoid_scaling(const Ellipsoid &E1, const Ellipsoid &E2) {
    // 1. the generators of both, the offset of the centers
    const Tensor H = priv_range_factor(E1), G = priv_range_factor(E2);
    const Tensor offset = aux_center(E2) - aux_center(E1);
    // 2. E2 reaches outside the affine hull of E1
    if (aux_outside_hull(H, G, offset)) {
        return std::numeric_limits<double>::infinity();
    }
    // 3. the greatest of the convex quadratic of E2 in the coordinates of E1 over the ball
    return aux_scaling_in_coordinates(H, G, offset);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

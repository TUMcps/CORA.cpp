// enclosing_probability - the enclosing density of a probabilistic zonotope on a grid
//
//           P(x) = max_mu N(x; mu, Sigma2),  mu among the sampled means
//
// The density of the hull sup_mu f(x; mu) of the laws in two dimensions [1, Def. 4], on a grid of
// 20 x 20 points over the interval hull of zonotope(m) in these dimensions: the largest Gaussian
// density of the covariance Sigma2 of the two dimensions, taken over the center if the means have
// no generators, else over 10 points on each edge of the outline of the means and the grid points
// inside it (a sampling: between the samples a value can lie below the hull's). A covariance whose
// second dimension is zero, with means that are zero there too, gets the variance 1 in it, so that
// a one-dimensional zonotope draws as a curve. dims index the covariance, the center and the means
// (docs/cora-differences.md).
//
// Syntax:
//           [X, Y, P] = P.enclosing_probability(m, dims);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           m - the m of the m-sigma bound of the grid's extent, finite and nonnegative
//           dims - the two dimensions, 0-based
//
// Outputs:
//           X - the first coordinate of the grid points (20, 20): X(i, j) = x_j
//           Y - the second coordinate (20, 20): Y(i, j) = y_i
//           P - the largest density at each grid point (20, 20)
//
// See also: max_density, zonotope
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/enclosingProbability.m
// CORA: contSet/@probZonotope/private/priv_gaussian.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/geometry.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/prob_zonotope/private/priv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of grid points per axis.
constexpr int64_t kGrid = 20;

/// The number of points sampled on each edge of the outline of the means.
constexpr int kEdgePoints = 10;


// The grid and the means --------------------------------------------------------------------------

/// The 2 x 2 covariance (row-major) of the two dimensions; the variance 1 in the second where it
/// and the means vanish there (a one-dimensional zonotope).
std::array<double, 4> aux_covariance(const Tensor &Sigma, const Zonotope &Z2) {
    const std::vector<double> S = Sigma.data();
    std::array<double, 4> out = {S[0], S[1], S[2], S[3]};
    const bool flat = S[1] == 0.0 && S[2] == 0.0 && S[3] == 0.0;
    const Tensor second =
        Tensor::concat({Z2.center().take({1}, 0).expand_dims(0), Z2.generators().take({1}, 1)}, 0);
    if (flat && second.abs().max().item() == 0.0) {
        out[3] = 1.0;
    }
    return out;
}

/// N points from a to b, both included, as MATLAB's linspace.
std::vector<double> aux_linspace(double a, double b, int64_t N) {
    std::vector<double> out(static_cast<std::size_t>(N));
    for (int64_t k = 0; k < N; ++k) {
        out[k] = a + (b - a) * static_cast<double>(k) / static_cast<double>(N - 1);
    }
    return out;
}

/// Whether p lies in the convex outline (counter-clockwise) up to tol: on its side of every edge,
/// or near the segment or point that a degenerate outline is.
bool aux_inside(const Outline &hull, const Point &p, double tol) {
    if (hull.size() < 3) {
        return segment_distance(p, hull.front(), hull.back()) <= tol;
    }
    for (std::size_t i = 0; i < hull.size(); ++i) {
        const Point &a = hull[i], &b = hull[(i + 1) % hull.size()];
        if (cross(sub(b, a), sub(p, a)) < -tol * norm(sub(b, a))) {
            return false;
        }
    }
    return true;
}

/// The means at which the densities are taken: the center if the means have no generators, else
/// kEdgePoints points on each edge of their outline and the grid points inside it.
std::vector<Point> aux_means(const Zonotope &Z2, const std::vector<Point> &grid) {
    const std::vector<double> c = Z2.center().data();
    if (Z2.nr_generators() == 0) {
        return {{c[0], c[1]}};
    }
    // the outline of the means, counter-clockwise; a segment has one edge
    const std::vector<double> V = Z2.vertices().data();
    std::vector<Point> corners;
    for (std::size_t k = 0; k + 1 < V.size(); k += 2) {
        corners.push_back({V[k], V[k + 1]});
    }
    const Outline hull = planar_hull(corners);
    const std::size_t edges = hull.size() < 3 ? hull.size() - 1 : hull.size();
    std::vector<Point> means = {hull.front()};
    for (std::size_t i = 0; i < edges; ++i) {
        const Point &a = hull[i], &b = hull[(i + 1) % hull.size()];
        const std::vector<double> x = aux_linspace(a[0], b[0], kEdgePoints);
        const std::vector<double> y = aux_linspace(a[1], b[1], kEdgePoints);
        for (int k = 0; k < kEdgePoints; ++k) {
            means.push_back({x[k], y[k]});
        }
    }
    // the grid points inside, up to the repository tolerance of the extent
    double scale = 1.0;
    for (const Point &q : corners) {
        scale = std::max({scale, std::abs(q[0]), std::abs(q[1])});
    }
    for (const Point &q : grid) {
        if (aux_inside(hull, q, resolve_tol(std::nullopt) * scale)) {
            means.push_back(q);
        }
    }
    return means;
}


// The densities -----------------------------------------------------------------------------------

/// The largest density of N(mu, S) over the means mu at every grid point (row-major).
std::vector<double> aux_densities(const std::array<double, 4> &S, const std::vector<Point> &grid,
                                  const std::vector<Point> &means, double peak) {
    const double det = S[0] * S[3] - S[1] * S[2];
    std::vector<double> P(grid.size(), 0.0);
    for (std::size_t g = 0; g < grid.size(); ++g) {
        for (const Point &mu : means) {
            const double d1 = grid[g][0] - mu[0], d2 = grid[g][1] - mu[1];
            const double q = (S[3] * d1 * d1 - (S[1] + S[2]) * d1 * d2 + S[0] * d2 * d2) / det;
            P[g] = std::max(P[g], peak * std::exp(-0.5 * q));
        }
    }
    return P;
}


/// The grid points of the box [lo, hi] of two dimensions, kGrid per axis, x slow and y fast (a
/// full factorial design).
std::vector<Point> aux_grid(const Interval &I) {
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    const std::vector<double> x = aux_linspace(lo[0], hi[0], kGrid);
    const std::vector<double> y = aux_linspace(lo[1], hi[1], kGrid);
    std::vector<Point> grid;
    for (int64_t j = 0; j < kGrid; ++j) {
        for (int64_t i = 0; i < kGrid; ++i) {
            grid.push_back({x[j], y[i]});
        }
    }
    return grid;
}

/// The peak of the density of the covariance S (row-major); a singular one has no density, which
/// is refused.
double aux_peak(const Tensor &like, const std::array<double, 4> &S) {
    const double peak = priv_density_peak(Tensor::like(like, {S[0], S[1], S[2], S[3]}, {2, 2}));
    if (std::isinf(peak)) {
        CORA_FAIL(Error::not_defined, "the covariance of the dimensions is singular: the laws have "
                                      "no density there");
    }
    return peak;
}

/// The coordinates and the densities as matrices (kGrid, kGrid), row i of y_i, column j of x_j,
/// from the grid points in the order of aux_grid.
std::tuple<Tensor, Tensor, Tensor> aux_matrices(const Tensor &like, const std::vector<Point> &grid,
                                                const std::vector<double> &dens) {
    std::vector<double> X(grid.size()), Y(grid.size()), P(grid.size());
    for (int64_t j = 0; j < kGrid; ++j) {
        for (int64_t i = 0; i < kGrid; ++i) {
            X[i * kGrid + j] = grid[j * kGrid + i][0];
            Y[i * kGrid + j] = grid[j * kGrid + i][1];
            P[i * kGrid + j] = dens[j * kGrid + i];
        }
    }
    return {Tensor::like(like, X, {kGrid, kGrid}), Tensor::like(like, Y, {kGrid, kGrid}),
            Tensor::like(like, P, {kGrid, kGrid})};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless m is a finite, nonnegative m and dims two dimensions in 0..n-1.
void aux_check_inputs(double m, const std::vector<int64_t> &dims, int64_t n) {
    priv_check_m(m);
    if (!(dims.size() == 2)) {
        CORA_FAIL(Error::wrong_value,
                  "dims must name two dimensions, got " + std::to_string(dims.size()));
    }
    for (const int64_t d : dims) {
        if (!(d >= 0 && d < n)) {
            CORA_FAIL(Error::wrong_value, "the dimension " + std::to_string(d) + " is outside 0.." +
                                              std::to_string(n - 1) + " (dimensions are 0-based)");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::tuple<Tensor, Tensor, Tensor>
ProbZonotope::enclosing_probability(double m, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(m, dims, dim());
    }

    // 1. the two dimensions: the covariance, the means and the grid over the confidence set's box
    const ProbZonotope P2 = project(dims);
    const std::array<double, 4> S = aux_covariance(P2.Sigma_, P2.Z_);
    const std::vector<Point> grid = aux_grid(P2.interval(m));
    // 2. the largest density at each grid point, over the sampled means
    const std::vector<double> dens =
        aux_densities(S, grid, aux_means(P2.Z_, grid), aux_peak(Sigma_, S));
    // 3. result: the coordinates and the values as matrices, row i of y_i, column j of x_j
    return aux_matrices(Sigma_, grid, dens);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

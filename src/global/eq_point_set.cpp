// eq_point_set - the center points of the regions of an equal-area partition of a sphere
//
// The areas are those of the caps of S^dim: the closed forms for dim up to 3 and the regularized
// incomplete beta function of dim / 2 and dim / 2 above, found by a continued fraction. The
// colatitude of a cap of a given area is the root of the area, found by bisection.
//
// Syntax:
//           std::vector<std::vector<double>> P = eq_point_set(dim, N);
//
// Inputs:
//           dim - the dimension of the sphere, at least 1
//           N - the number of regions, at least 1
//
// Outputs:
//           P - the N points, each with dim + 1 coordinates and unit length
//
// See also: Ellipsoid::boundary
//
// References:
//    [1] P. Leopardi. "A partition of the unit sphere into regions of equal area and small
//        diameter", Electronic Transactions on Numerical Analysis 25, 2006, pp. 309-327.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Paul Leopardi
// CORA: global/thirdparty/eq_sphere_partitions/eq_partitions/eq_point_set.m
// CORA: global/thirdparty/eq_sphere_partitions/eq_partitions/eq_point_set_polar.m
// CORA: global/thirdparty/eq_sphere_partitions/eq_partitions/eq_caps.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/eq_point_set.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Areas -------------------------------------------------------------------------------------------

constexpr double kPi = std::numbers::pi;

/// The regularized incomplete beta function I_x(a, b), by the continued fraction of Lentz.
double aux_betainc(double x, double a, double b) {
    if (x <= 0.0 || x >= 1.0) {
        return x <= 0.0 ? 0.0 : 1.0;
    }
    if (x > (a + 1.0) / (a + b + 2.0)) {
        return 1.0 - aux_betainc(1.0 - x, b, a);
    }
    // the factor in front of the continued fraction
    const double front = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                                  a * std::log(x) + b * std::log1p(-x)) /
                         a;
    const double tiny = numerics::kTiny;
    // the continued fraction by Lentz's method, a term per step
    double f = 1.0, c = 1.0, d = 0.0;
    for (int i = 0; i <= 500; ++i) {
        const int m = i / 2;
        double numerator = 1.0;
        if (i > 0) {
            numerator = i % 2 == 0
                            ? m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
                            : -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        }
        d = 1.0 + numerator * d;
        d = 1.0 / (std::abs(d) < tiny ? tiny : d);
        c = 1.0 + numerator / c;
        c = std::abs(c) < tiny ? tiny : c;
        const double cd = c * d;
        f *= cd;
        if (std::abs(1.0 - cd) < numerics::kFractionConverged) {
            break;
        }
    }
    return front * (f - 1.0);
}

/// The area of the unit sphere S^dim.
double aux_area_of_sphere(int dim) {
    const double power = (dim + 1) / 2.0;
    return 2.0 * std::pow(kPi, power) / std::tgamma(power);
}

/// The area of the cap of S^dim of the spherical radius s.
double aux_area_of_cap(int dim, double s) {
    if (dim == 1) {
        return 2.0 * s;
    }
    if (dim == 2) {
        return 4.0 * kPi * std::pow(std::sin(s / 2.0), 2);
    }
    if (dim == 3 && s >= kPi / 6.0 && s <= kPi * 5.0 / 6.0) {
        return (2.0 * s - std::sin(2.0 * s)) * kPi;
    }
    return aux_area_of_sphere(dim) *
           aux_betainc(std::pow(std::sin(s / 2.0), 2), dim / 2.0, dim / 2.0);
}

/// The area of the region ideally one Nth of the sphere.
double aux_area_of_ideal_region(int dim, int N) { return aux_area_of_sphere(dim) / N; }

/// The spherical radius of the cap of the given area.
double aux_sradius_of_cap(int dim, double area) {
    if (dim == 1) {
        return area / 2.0;
    }
    if (dim == 2) {
        return 2.0 * std::asin(std::sqrt(area / kPi) / 2.0);
    }
    const double whole = aux_area_of_sphere(dim);
    if (area >= whole) {
        return kPi;
    }
    const bool flipped = 2.0 * area > whole;
    const double target = flipped ? whole - area : area;
    double lo = 0.0, hi = kPi;
    for (int step = 0; step < 200; ++step) {
        const double mid = 0.5 * (lo + hi);
        (aux_area_of_cap(dim, mid) < target ? lo : hi) = mid;
    }
    return flipped ? kPi - 0.5 * (lo + hi) : 0.5 * (lo + hi);
}


// The caps ----------------------------------------------------------------------------------------

/// The colatitudes of the caps of the partition and the number of regions in each collar, the
/// first and the last of n_regions being the polar caps.
struct Caps {
    /// The colatitude of the end of each cap and collar.
    std::vector<double> colatitude;
    /// The number of regions in each: 1, the collars, 1.
    std::vector<int> regions;
};

/// The nearest integer to x, a near tie (within 1e-9 of a half) rounded down: ties like 3.5 arise
/// exactly in theory (S^2 in 9 regions), and the last bit of sin and asin differs between math
/// libraries, so lround alone would split the regions differently on different platforms.
int aux_round_ties_down(double x) {
    const double below = std::floor(x);
    return std::abs(x - below - 0.5) < numerics::kRoundingTie ? int(below) : int(std::lround(x));
}

/// The caps of the equal-area partition of S^dim (dim at least 2) into N regions.
Caps aux_caps(int dim, int N) {
    if (N == 1) {
        return {{kPi}, {1}};
    }
    const double ideal = aux_area_of_ideal_region(dim, N);
    const double polar = N == 2 ? kPi / 2.0 : aux_sradius_of_cap(dim, ideal);
    const double angle = std::pow(ideal, 1.0 / dim);
    const int collars =
        N > 2 && angle > 0.0 ? std::max(1, aux_round_ties_down((kPi - 2.0 * polar) / angle)) : 0;
    // the ideal numbers of regions per collar, rounded so that the total error stays below 1/2
    std::vector<double> ideal_regions(std::size_t(collars) + 2, 1.0);
    const double fitting = collars > 0 ? (kPi - 2.0 * polar) / collars : 0.0;
    for (int c = 1; c <= collars; ++c) {
        ideal_regions[std::size_t(c)] = (aux_area_of_cap(dim, polar + c * fitting) -
                                         aux_area_of_cap(dim, polar + (c - 1) * fitting)) /
                                        ideal;
    }
    // the numbers of regions, rounded so that the accumulated error stays below 1/2
    Caps caps{std::vector<double>(ideal_regions.size()), std::vector<int>(ideal_regions.size())};
    double discrepancy = 0.0;
    for (std::size_t i = 0; i < ideal_regions.size(); ++i) {
        caps.regions[i] = aux_round_ties_down(ideal_regions[i] + discrepancy);
        discrepancy += ideal_regions[i] - caps.regions[i];
    }
    // the colatitudes of the collars from the areas of the regions so far
    caps.colatitude[0] = polar;
    int subtotal = 1;
    for (int c = 1; c <= collars; ++c) {
        subtotal += caps.regions[std::size_t(c)];
        caps.colatitude[std::size_t(c)] = aux_sradius_of_cap(dim, subtotal * ideal);
    }
    caps.colatitude[std::size_t(collars) + 1] = kPi;
    return caps;
}


// Points ------------------------------------------------------------------------------------------

/// The offset of the points of a collar of n_top regions against the one above, of n_bot below.
double aux_circle_offset(int n_top, int n_bot) {
    return (1.0 / n_bot - 1.0 / n_top) / 2.0 +
           double(std::gcd(n_top, n_bot)) / (2.0 * n_top * n_bot);
}

/// The points of the partition of S^dim into N regions in polar coordinates, one point per column
/// (dim coordinates: the angles of longitude, then the colatitudes).
std::vector<std::vector<double>> aux_polar_points(int dim, int N) {
    if (N == 1) {
        return {std::vector<double>(std::size_t(dim), 0.0)};
    }
    if (dim == 1) {
        std::vector<std::vector<double>> points;
        for (int i = 1; i <= N; ++i) {
            points.push_back({i * 2.0 * kPi / N - kPi / N});
        }
        return points;
    }
    // the polar cap, then collar by collar, the south pole last
    const Caps caps = aux_caps(dim, N);
    const int collars = int(caps.regions.size()) - 2;
    std::vector<std::vector<double>> points(1, std::vector<double>(std::size_t(dim), 0.0));
    double offset = 0.0;
    // each collar: the points of the circle in it, turned by the offset against the one above
    for (int c = 1; c <= collars; ++c) {
        const int in_collar = caps.regions[std::size_t(c)];
        const double point_colat =
            0.5 * (caps.colatitude[std::size_t(c) - 1] + caps.colatitude[std::size_t(c)]);
        for (std::vector<double> p : aux_polar_points(dim - 1, in_collar)) {
            if (dim == 2) {
                p[0] = std::fmod(p[0] + 2.0 * kPi * offset, 2.0 * kPi);
            }
            p.push_back(point_colat);
            points.push_back(p);
        }
        if (dim == 2) {
            offset += aux_circle_offset(in_collar, caps.regions[std::size_t(c) + 1]);
            offset -= std::floor(offset);
        }
    }
    // the point of the south polar cap
    std::vector<double> south(std::size_t(dim), 0.0);
    south.back() = kPi;
    points.push_back(south);
    return points;
}

/// The Cartesian point (dim + 1 coordinates) of the polar coordinates s (dim angles).
std::vector<double> aux_polar_to_cartesian(const std::vector<double> &s) {
    const std::size_t dim = s.size();
    std::vector<double> x(dim + 1, 0.0);
    double sinprod = 1.0;
    for (std::size_t k = dim; k >= 2; --k) {
        x[k] = sinprod * std::cos(s[k - 1]);
        sinprod *= std::sin(s[k - 1]);
    }
    x[1] = sinprod * std::sin(s[0]);
    x[0] = sinprod * std::cos(s[0]);
    const double r = std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.0));
    if (r != 1.0) {
        for (double &v : x) {
            v /= r;
        }
    }
    return x;
}

/// The Cartesian points of the polar points.
std::vector<std::vector<double>> aux_to_cartesian(const std::vector<std::vector<double>> &polar) {
    std::vector<std::vector<double>> points;
    points.reserve(polar.size());
    for (const std::vector<double> &s : polar) {
        points.push_back(aux_polar_to_cartesian(s));
    }
    return points;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<double>> eq_point_set(int dim, int N) {
    // 1. the points in polar coordinates
    const std::vector<std::vector<double>> polar = aux_polar_points(dim, N);
    // 2. in Cartesian coordinates
    return aux_to_cartesian(polar);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

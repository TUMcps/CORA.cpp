// test_linear_sys_verify_geometry - the containments and distances of reachavoid:zonotope
//
// Every value against a closed form: the support of a zonotope by its vertices, the erosion of a
// box or a parallelogram by the 1-norm ball, the 1-norm distance of a box to a halfspace (the gap
// of the supports over the largest entry of the normal) and to a box (the sum of the gaps), the
// hull of a box cut by a halfspace (each coordinate with the others at their cheapest), and the
// distances of points. The linear programs are so held to the optimum, not only to a number.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA tests verify as a whole

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_ra_geometry.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;
constexpr double kTol = 1e-9;
constexpr double kInf = std::numeric_limits<double>::infinity();

bool near(double a, double b) { return std::abs(a - b) <= kTol * (1.0 + std::abs(b)); }

/// The polytope of the rows a'y <= b, times sign, as a specification gives them.
Poly aux_poly(const std::vector<Vec> &a, const Vec &b, double sign = 1.0) {
    std::vector<SpecRow> rows;
    rows.reserve(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        rows.push_back({a[i], b[i]});
    }
    return priv_ra_polytope(rows, static_cast<int64_t>(a.front().size()), sign);
}

/// The box lo <= x <= hi with its hull.
Poly aux_box_poly(const Vec &lo, const Vec &hi) {
    std::vector<Vec> a;
    Vec b;
    for (std::size_t d = 0; d < lo.size(); ++d) {
        Vec e(lo.size(), 0.0);
        e[d] = 1.0;
        a.push_back(e);
        b.push_back(hi[d]);
        e[d] = -1.0;
        a.push_back(e);
        b.push_back(-lo[d]);
    }
    Poly P = aux_poly(a, b);
    P.is_bounded = priv_ra_polytope_hull(P);
    return P;
}

/// The box c +- r as a zonotope.
ZHost aux_box(const Vec &c, const Vec &r) {
    const int n = static_cast<int>(c.size());
    ZHost Z{n, n, c, Vec(std::size_t(n) * n, 0.0)};
    for (int i = 0; i < n; ++i) {
        Z.G[std::size_t(i) * n + i] = r[i];
    }
    return Z;
}

/// A vector of small multiples of 1/4.
Vec aux_draw(Rng &rng, std::size_t n, int range) {
    Vec v = rng.uniform(n, -range, range);
    for (double &x : v) {
        x = std::round(x) / 4.0;
    }
    return v;
}

/// The largest a'x over the zonotope, by every vertex of its factors.
double aux_vertex_support(const ZHost &Z, const Vec &a) {
    double best = -kInf;
    for (int mask = 0; mask < (1 << Z.m); ++mask) {
        double v = 0;
        for (int i = 0; i < Z.n; ++i) {
            double x = Z.c[i];
            for (int j = 0; j < Z.m; ++j) {
                x += ((mask >> j) & 1 ? 1.0 : -1.0) * Z.G[i * Z.m + j];
            }
            v += a[i] * x;
        }
        best = std::max(best, v);
    }
    return best;
}

/// The rows of a polytope have unit normals, the offsets scaled with them.
void unit_rows() {
    const Poly P = aux_poly({{3, 4}, {0, -2}}, {10, 6});
    check(P.rows == 2 && P.dim == 2 && P.A == Vec{0.6, 0.8, 0, -1} && P.b == Vec{2, 3}, "rows");
    const Poly Q = aux_poly({{3, 4}}, {10}, -1.0);
    check(Q.A == Vec{-0.6, -0.8} && Q.b == Vec{-2}, "the complement of a halfspace");
    Poly triangle = aux_poly({{-1, 0}, {0, -1}, {1, 1}}, {0.5, 1, 2});
    check(priv_ra_polytope_hull(triangle), "a triangle is bounded");
    check(near(triangle.lo[0], -0.5) && near(triangle.lo[1], -1) && near(triangle.hi[0], 3) &&
              near(triangle.hi[1], 2.5),
          "the hull of the triangle");
    Poly wedge = aux_poly({{-1, 0}, {0, -1}}, {0, 0});
    check(!priv_ra_polytope_hull(wedge), "a wedge is unbounded");
}

/// max over the rows of a'x - b over a zonotope, against its vertices.
void containment_of_zonotopes() {
    Rng rng(11);
    for (int trial = 0; trial < 60; ++trial) {
        const int n = 2 + trial % 2, m = 1 + trial % 5;
        const ZHost Z{n, m, aux_draw(rng, n, 8), aux_draw(rng, std::size_t(n) * m, 8)};
        std::vector<Vec> a;
        for (int i = 0; i < 3; ++i) {
            Vec row = aux_draw(rng, n, 8);
            row[0] = row[0] == 0 ? 1.0 : row[0];
            a.push_back(row);
        }
        const Poly P = aux_poly(a, aux_draw(rng, 3, 8));
        double want = -kInf;
        for (int i = 0; i < 3; ++i) {
            const Vec u(P.A.begin() + i * n, P.A.begin() + (i + 1) * n);
            want = std::max(want, aux_vertex_support(Z, u) - P.b[i]);
        }
        const std::string at = "zonotope " + std::to_string(trial);
        check(near(priv_ra_containment_check_zono(Z, P), want), at + ": largest violation");
        // the inner set without a ball is the zonotope
        check(near(priv_ra_containment_check_inner({Z, 0.0}, P), want), at + ": inner, no ball");
    }
}

/// The erosion by the 1-norm ball: a box loses rho on every side; a parallelogram of the facet
/// normals n_k loses rho |n_k|_inf in the offset of k.
void containment_of_inner_sets() {
    const ZHost Z = aux_box({1.0, -2.0}, {2.0, 1.0});
    const Poly P = aux_poly({{3, 4}, {-1, 1}}, {1, 0});
    for (const double rho : {0.25, 1.0}) {
        const double first = 0.6 * 1 + 0.8 * -2 + 0.6 * (2 - rho) + 0.8 * (1 - rho) - 0.2;
        const double second = (-1 - 2 + (2 - rho) + (1 - rho)) / std::sqrt(2.0);
        check(near(priv_ra_containment_check_inner({Z, rho}, P), std::max(first, second)),
              "a box eroded by " + std::to_string(rho));
    }
    check(std::isnan(priv_ra_containment_check_inner({Z, 1.5}, P)), "a ball wider than the box");
    // generators (2, 1) and (0, 1): the facets |x| <= 2 and |2 y - x| <= 2
    const ZHost S{2, 2, {0.0, 0.0}, {2.0, 0.0, 1.0, 1.0}};
    const double rho = 0.5;
    const auto along = [&](double a1, double a2, double want) {
        const Poly Q = aux_poly({{a1, a2}}, {0});
        const double norm = std::hypot(a1, a2);
        check(near(priv_ra_containment_check_inner({S, rho}, Q), want / norm),
              "a parallelogram along " + std::to_string(a1) + " " + std::to_string(a2));
    };
    along(1, 0, 2 - rho);
    along(-1, 2, 2 - 2 * rho);
}

/// The 1-norm distance to a halfspace and to a box, and whether they intersect.
void distances_to_sets() {
    Rng rng(12);
    for (int trial = 0; trial < 80; ++trial) {
        const std::size_t n = 2 + std::size_t(trial % 2);
        const Vec c = aux_draw(rng, n, 12);
        Vec r = aux_draw(rng, n, 6);
        for (double &v : r) {
            v = std::abs(v) + 0.5;
        }
        const double rho = trial % 4 == 0 ? 0.25 : 0.0;
        Vec a = aux_draw(rng, n, 8);
        a[1] = a[1] == 0 ? -1.0 : a[1];
        const double b = aux_draw(rng, 1, 8)[0];
        // the halfspace: the gap of the box in the largest entry of its unit normal
        const Poly H = aux_poly({a}, {b});
        double gap = -H.b[0], largest = 0;
        for (std::size_t d = 0; d < n; ++d) {
            gap += H.A[d] * c[d] - std::abs(H.A[d]) * (r[d] - rho);
            largest = std::max(largest, std::abs(H.A[d]));
        }
        const std::string at = "distance " + std::to_string(trial);
        const double want = std::max(0.0, gap / largest);
        check(near(priv_ra_intersection_check_inner({aux_box(c, r), rho}, H), want),
              at + ": to a halfspace");
        // to a box: the gaps of the coordinates add up
        const Vec mid = aux_draw(rng, n, 16);
        Vec lo(n), hi(n);
        double sum = 0;
        for (std::size_t d = 0; d < n; ++d) {
            lo[d] = mid[d] - 0.25;
            hi[d] = mid[d] + 0.5;
            sum += std::max({0.0, lo[d] - (c[d] + r[d] - rho), (c[d] - r[d] + rho) - hi[d]});
        }
        const Poly B = aux_box_poly(lo, hi);
        check(near(priv_ra_intersection_check_inner({aux_box(c, r), rho}, B), sum),
              at + ": to a box");
        if (rho == 0.0) {
            check(priv_ra_intersection_check_fast(aux_box(c, r), B) == (sum == 0), at + ": meets");
            check(priv_ra_intersection_check_fast(aux_box(c, r), H) == (gap <= 0), at + ": side");
        }
    }
    // |x| + |y| <= 2 and a box past its corner: no row and no hull separates, only the program
    const ZHost diamond{2, 2, {0.0, 0.0}, {1.0, 1.0, 1.0, -1.0}};
    const Poly past = aux_box_poly({1.25, 1.25}, {2.0, 2.0});
    check(!priv_ra_intersection_check_fast(diamond, past), "a box past the corner");
    check(priv_ra_intersection_check_fast(diamond, aux_box_poly({0.75, 0.75}, {2.0, 2.0})),
          "a box at the edge");
    check(std::isnan(priv_ra_intersection_check_inner({aux_box({0, 0}, {1, 1}), 1.5}, past)),
          "an empty inner set");
}

/// The hull of a box cut by a halfspace a'x <= b, and twice the norm of its radius.
void hulls_of_intersections() {
    Rng rng(13);
    int met = 0;
    for (int trial = 0; trial < 80; ++trial) {
        const std::size_t n = 2 + std::size_t(trial % 2);
        const Vec c = aux_draw(rng, n, 8);
        const Vec r(n, 1.0 + 0.25 * (trial % 3));
        Vec a = aux_draw(rng, n, 8);
        a[0] = a[0] == 0 ? 1.0 : a[0];
        const Poly H = aux_poly({a}, {aux_draw(rng, 1, 16)[0]});
        // the smallest a'x of the box, and of it without one coordinate
        double least = 0;
        for (std::size_t d = 0; d < n; ++d) {
            least += H.A[d] * c[d] - std::abs(H.A[d]) * r[d];
        }
        const std::string at = "hull " + std::to_string(trial);
        Vec lo, hi;
        const bool meets = priv_ra_intersection_hull(aux_box(c, r), H, lo, hi);
        check(meets == (least <= H.b[0]), at + ": whether they intersect");
        const double distance = priv_ra_distance_intersection_zono(aux_box(c, r), H);
        if (!meets) {
            check(std::isnan(distance), at + ": no distance");
            continue;
        }
        // the hull coordinate by coordinate, from what the others leave
        ++met;
        double sum = 0;
        for (std::size_t d = 0; d < n; ++d) {
            const double rest = least - (H.A[d] * c[d] - std::abs(H.A[d]) * r[d]);
            double low = c[d] - r[d], high = c[d] + r[d];
            if (H.A[d] > 0) {
                high = std::min(high, (H.b[0] - rest) / H.A[d]);
            } else if (H.A[d] < 0) {
                low = std::max(low, (H.b[0] - rest) / H.A[d]);
            }
            check(near(lo[d], low) && near(hi[d], high), at + ": coordinate " + std::to_string(d));
            sum += 0.25 * (high - low) * (high - low);
        }
        check(near(distance, 2 * std::sqrt(sum)), at + ": the distance");
    }
    check(met > 30 && met < 80, "both kinds: " + std::to_string(met));
}

/// The distances of points to a polytope, its boundary and its hull.
void distances_of_points() {
    const Poly B = aux_box_poly({0, 0, 0}, {1, 2, 3});
    check(near(priv_ra_distance_to_boundary(B, {0.25, 1.0, 1.5}), 0.25), "inside");
    check(near(priv_ra_distance_to_boundary(B, {0.5, 2.5, 1.5}), 0.5), "nearest boundary");
    // the hull, as CORA: the bound passed minus p, so negative above and positive below
    check(priv_ra_distance_interval_point(B, {0.5, 1, 1}) == 0, "in the hull");
    check(near(priv_ra_distance_interval_point(B, {1.5, -2, 4}), -0.5 + 2 - 1), "outside");
    check(near(priv_ra_distance_poly_point(B, {1.5, 1, 1}), 0.5), "one row violated");
    check(near(priv_ra_distance_poly_point(B, {1.5, 2.25, 1}), 0.75), "two of three: 1-norm");
    check(near(priv_ra_distance_poly_point(B, {4, 6, 15}), std::hypot(3, 4, 12)),
          "as many as dimensions: to the vertex");
    // a corner of slanted rows, the point beyond both
    const Poly corner = aux_poly({{3, 4}, {4, -3}}, {25, 0});
    check(near(priv_ra_distance_poly_point(corner, {9, 7}), std::hypot(6, 3)), "slanted corner");
    // contained up to the tolerance of polytopes
    check(priv_ra_contains(B, {1, 2, 3}) && priv_ra_contains(B, {1 + 1e-13, 2, 3}), "on it");
    check(!priv_ra_contains(B, {1 + 1e-6, 2, 3}), "beyond it");
}

/// The scale 10 - 9 t / t_end: 10 at the start, 1 at the end, the smallest over the points.
void scales() {
    check(near(priv_ra_scale_min({0, 1, 2, 4}), 1), "to the end");
    check(near(priv_ra_scale_min({0, 8, 4}), 10 - 9 * 2), "a point after the last one");
    check(near(priv_ra_scale_min({3}), 1), "one point");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. polytopes and containments
    unit_rows();
    containment_of_zonotopes();
    containment_of_inner_sets();
    // 2. distances and hulls
    distances_to_sets();
    hulls_of_intersections();
    distances_of_points();
    scales();
    return test::finish("linearSys verify geometry");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

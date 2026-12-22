// test_polytope_programs_property - the programs and the compaction of random polytopes
//
// On seeded random polytopes with the box |x| <= 3 (so that a brute-force enumeration of the
// vertices is an independent reference): the support value along a random direction is the largest
// value at a vertex and is attained by a feasible point, the emptiness test agrees with the vertex
// enumeration, the Chebyshev center has the largest inscribed radius of all sampled points, a point
// is in the hull of a cloud exactly when the extreme points hold it, the equalities as pairs of
// inequalities hold the same points, and every method of compact keeps the set of points (on points
// away from the boundary) and never adds rows.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/polytope/solver_programs
// PROPERTY: contSet/@polytope/private/priv_supportFunc.m
// PROPERTY: contSet/@polytope/private/priv_representsa_emptySet.m
// PROPERTY: contSet/@polytope/private/priv_feasiblePoint.m
// PROPERTY: contSet/@polytope/private/priv_equalityToInequality.m
// PROPERTY: contSet/@polytope/private/priv_normalizeConstraints.m
// PROPERTY: contSet/@polytope/private/priv_compact_zeros.m
// PROPERTY: contSet/@polytope/private/priv_compact_toEquality.m
// PROPERTY: contSet/@polytope/private/priv_compact_alignedIneq.m
// PROPERTY: contSet/@polytope/private/priv_compact_alignedEq.m
// PROPERTY: contSet/@polytope/private/priv_compact_1D.m
// PROPERTY: contSet/@polytope/private/priv_compact_2D.m
// PROPERTY: contSet/@polytope/private/priv_compact_nD.m
// PROPERTY: contSet/@polytope/private/priv_compact_all.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "polytope_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The slack b - A x of the row i of the halfspaces of H at x (negative: violated).
double slack(const HostH &H, size_t i, const Row &x) {
    double s = H.b[i];
    for (size_t j = 0; j < x.size(); ++j) {
        s -= H.A[i][j] * x[j];
    }
    return s;
}

bool inside(const HostH &H, const Row &x, double tol) {
    for (size_t i = 0; i < H.A.size(); ++i) {
        if (slack(H, i, x) < -tol) {
            return false;
        }
    }
    return true;
}

/// The vertices of the bounded polytope in R^2 by intersecting every pair of boundary lines.
Rows brute_vertices(const HostH &H) {
    Rows out;
    for (size_t i = 0; i < H.A.size(); ++i) {
        for (size_t j = i + 1; j < H.A.size(); ++j) {
            const double det = H.A[i][0] * H.A[j][1] - H.A[i][1] * H.A[j][0];
            if (std::abs(det) < 1e-9) {
                continue;
            }
            const Row x = {(H.b[i] * H.A[j][1] - H.A[i][1] * H.b[j]) / det,
                           (H.A[i][0] * H.b[j] - H.b[i] * H.A[j][0]) / det};
            if (inside(H, x, 1e-9)) {
                out.push_back(x);
            }
        }
    }
    return out;
}

double dot(const Row &a, const Row &b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

/// The support, the emptiness, the boundedness and the Chebyshev center against the brute force.
void programs(Rng &rng) {
    for (int rep = 0; rep < 12; ++rep) {
        const Polytope P = test::random_polytope(rng, 2, 4 + rep % 4);
        const HostH H = priv_host_h(P.constraints());
        // the vertices by intersecting every pair of boundary lines
        const Rows V = brute_vertices(H);
        check(priv_is_bounded(H), "bounded: the box bounds it");
        if (V.empty()) {
            check(priv_is_empty(H), "empty: no vertex, no point");
            continue;
        }
        check(!priv_is_empty(H), "empty: a vertex is a point");
        for (int s = 0; s < 4; ++s) {
            // the support along a random direction against the best vertex
            const Row d = rng.normal(2, 1.0);
            double best = -1e300;
            for (const Row &v : V) {
                best = std::max(best, dot(d, v));
            }
            const Support sup = priv_support(H, d, true);
            check(sup.status == Support::Status::optimal && std::abs(sup.value - best) < 1e-8,
                  "support: the largest value at a vertex, off by " +
                      std::to_string(std::abs(sup.value - best)));
            check(inside(H, sup.x, 1e-8) && std::abs(dot(d, sup.x) - sup.value) < 1e-8,
                  "support: the point is feasible and attains the value");
            // the minimum
            const Support low = priv_support(H, d, false);
            double least = 1e300;
            for (const Row &v : V) {
                least = std::min(least, dot(d, v));
            }
            check(std::abs(low.value - least) < 1e-8, "support: the minimum");
        }
        // the Chebyshev center has the largest inscribed radius of the sampled points
        const std::optional<Row> c = priv_chebyshev_center(H);
        check(c.has_value() && inside(H, *c, 1e-8), "chebyshev: the center is in the set");
        const auto radius = [&](const Row &x) {
            double r = 1e300;
            for (size_t i = 0; i < H.A.size(); ++i) {
                r = std::min(r, slack(H, i, x) / std::sqrt(dot(H.A[i], H.A[i])));
            }
            return r;
        };
        if (c) {
            double larger = -1e300;
            for (int s = 0; s < 400; ++s) {
                larger = std::max(larger, radius(rng.uniform(2, -3.0, 3.0)));
            }
            check(radius(*c) >= larger - 1e-9, "chebyshev: no sampled point has a larger ball");
        }
    }
    // a contradicting row makes the set empty; an open polytope is unbounded
    const HostH none = priv_host_h(
        Polytope(Tensor::from_data({1, 0, -1, 0}, {2, 2}), Tensor::from_data({-1.0, -1.0}, {2}))
            .constraints());
    check(priv_is_empty(none) && !priv_chebyshev_center(none).has_value(),
          "empty: x <= -1 and x >= 1");
    const HostH open = priv_host_h(
        Polytope(Tensor::from_data({1, 0}, {1, 2}), Tensor::from_data({1.0}, {1})).constraints());
    check(!priv_is_bounded(open) && priv_support(open, {1.0, 0.0}, true).value == 1.0 &&
              std::isinf(priv_support(open, {-1.0, 0.0}, true).value) &&
              priv_support(open, {0.0, 1.0}, true).status == Support::Status::unbounded,
          "support: an open polytope is unbounded along the free directions");
}

/// A point is in the hull of a cloud exactly when the extreme points hold it.
void hulls(Rng &rng) {
    for (int rep = 0; rep < 8; ++rep) {
        Rows cloud;
        for (int i = 0; i < 12; ++i) {
            cloud.push_back(rng.normal(2, 1.0));
        }
        const std::vector<int64_t> keep = priv_extreme_points(cloud);
        Rows extremes;
        for (const int64_t i : keep) {
            extremes.push_back(cloud[size_t(i)]);
        }
        bool all_in = true;
        for (const Row &p : cloud) {
            all_in = all_in && priv_in_hull(extremes, p);
        }
        check(all_in, "extreme points: every point of the cloud is in their hull");
        // every extreme point is outside the hull of the others
        bool needed = true;
        for (size_t k = 0; k < extremes.size(); ++k) {
            Rows rest;
            for (size_t i = 0; i < extremes.size(); ++i) {
                if (i != k) {
                    rest.push_back(extremes[i]);
                }
            }
            needed = needed && !priv_in_hull(rest, extremes[k]);
        }
        check(needed, "extreme points: each is outside the hull of the others");
        // a point far away is outside, the centroid inside
        check(!priv_in_hull(cloud, {50.0, 50.0}), "in hull: a far point is outside");
        Row centroid(2, 0.0);
        for (const Row &p : cloud) {
            centroid[0] += p[0] / 12;
            centroid[1] += p[1] / 12;
        }
        check(priv_in_hull(cloud, centroid), "in hull: the centroid is inside");
    }
}

/// Stated property: the hull programs answer the same for a cloud times s about any center: a
/// square, its center and a point beyond an edge.
void hulls_at_every_scale() {
    for (int e = -300; e <= 300; e += 10) {
        const double s = std::pow(10.0, e);
        // about the origin, and about a point of the size 1 where s is above its rounding
        for (const double c : {0.0, 1.0}) {
            if (c != 0.0 && (e < -10 || e > 0)) {
                continue;
            }
            const auto at = [&](double x, double y) { return Row{c + x * s, c + y * s}; };
            const Rows square = {at(-1, -1), at(1, -1), at(-1, 1), at(1, 1), at(0.25, 0.5)};
            const std::string where = " at 1e" + std::to_string(e);
            check(priv_extreme_points(square) == std::vector<int64_t>{0, 1, 2, 3},
                  "extreme points of a square" + where);
            check(!priv_in_hull(square, at(1.5, 0.0)) && priv_in_hull(square, at(0.5, 0.5)),
                  "in hull" + where);
        }
    }
}

/// The equalities as pairs of inequalities, and every method of compact, keep the points.
void equalities_and_compaction(Rng &rng) {
    // an equality a x = c, as [A; Ae; -Ae]
    for (int rep = 0; rep < 6; ++rep) {
        const Tensor A = Tensor::from_data(rng.normal(6, 1.0), {3, 2}),
                     Ae = Tensor::from_data(rng.normal(2, 1.0), {1, 2}),
                     b = Tensor::from_data(rng.uniform(3, 0.5, 2.0), {3}),
                     be = Tensor::from_data(rng.uniform(1, -0.5, 0.5), {1});
        const HostH H = priv_host_h(Polytope(A, b, Ae, be).constraints());
        const auto [rows, offsets] = priv_equality_to_inequality(H);
        check(rows.size() == H.A.size() + 2 * H.Ae.size() && offsets.size() == rows.size(),
              "equalities: three rows from one");
        HostH pair{H.n, rows, offsets, {}, {}};
        bool same = true;
        for (int s = 0; s < 40; ++s) {
            // points on the line a x = c (so that the equality holds) and off it
            const Row a = H.Ae[0];
            const double t = rng.uniform(-2.0, 2.0), off = rng.uniform(-0.2, 0.2) * (s % 2);
            const double aa = dot(a, a);
            const Row x = {H.be[0] * a[0] / aa - t * a[1] + off * a[0],
                           H.be[0] * a[1] / aa + t * a[0] + off * a[1]};
            const bool original = inside(H, x, 0.0) && std::abs(dot(a, x) - H.be[0]) <= 1e-12;
            same = same && (original == inside(pair, x, 1e-12) ||
                            std::abs(std::abs(dot(a, x) - H.be[0])) < 1e-9);
        }
        check(same, "equalities: the pairs of inequalities hold the same points");
    }
    // compact keeps the set, never adds rows, and is idempotent in the rows
    int shrunk = 0;
    for (int rep = 0; rep < 16; ++rep) {
        const int n = 2 + rep % 2;
        Polytope base = test::random_polytope(rng, n, 5);
        // add aligned copies (scaled, looser) and a zero row
        Tensor A = base.A(), b = base.b();
        A = Tensor::concat({A, A.slice(-2, 0, 2) * 2.0, Tensor::zeros({1, n})}, -2);
        b = Tensor::concat({b, b.slice(-1, 0, 2) * 2.0 + 0.5, Tensor::from_data({1.0}, {1})}, -1);
        const Polytope P(A, b);
        const int64_t rows = P.A().shape()[0];
        const Tensor points = Tensor::from_data(rng.uniform(60 * size_t(n), -3.5, 3.5), {60, n});
        const std::vector<double> flat = points.data();
        for (const char *method : {"all", "A", "aligned", "zeros", "AtoAe"}) {
            const Polytope C = P.compact(method);
            check(C.A().shape()[0] + C.Ae().shape()[0] <= rows + 1,
                  std::string("compact ") + method + ": no new rows");
            const std::vector<double> before = P.contains(points).tensor().data(),
                                      after = C.contains(points).tensor().data();
            // skip the points near the boundary: the tolerance of the test decides there
            const HostH H = priv_host_h(P.constraints());
            bool same = true;
            for (size_t s = 0; s < before.size(); ++s) {
                Row x(flat.begin() + std::ptrdiff_t(s) * n,
                      flat.begin() + std::ptrdiff_t(s + 1) * n);
                double least = 1e300;
                for (size_t i = 0; i < H.A.size(); ++i) {
                    least = std::min(least, std::abs(slack(H, i, x)));
                }
                same = same && (before[s] == after[s] || least < 1e-6);
            }
            check(same, std::string("compact ") + method + ": the same points");
            if (std::string(method) == "all") {
                const Polytope again = C.compact("all");
                // a second pass (CORA's 2D "all" can leave a row, also in MATLAB) keeps the points
                const Tensor probe =
                    Tensor::from_data(rng.uniform(400 * size_t(n), -4.0, 4.0), {400, n});
                const std::vector<double> m1 = C.contains(probe).tensor().data(),
                                          m2 = again.contains(probe).tensor().data();
                check(m1 == m2 && again.A().shape()[0] <= C.A().shape()[0],
                      "compact all: a second pass keeps the points");
                shrunk += C.A().shape()[0] < rows;
            }
        }
    }
    check(shrunk == 16, "compact all: the redundant rows go on every draw");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(30);
    programs(rng);
    hulls(rng);
    hulls_at_every_scale();
    equalities_and_compaction(rng);
    return test::finish("polytope programs property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

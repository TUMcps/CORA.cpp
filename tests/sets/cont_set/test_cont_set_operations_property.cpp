// test_cont_set_operations_property - operations of level sets, polygons, bundles and other sets

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner, Mark Wetzlinger
// CORA: contSet/@levelSet/not.m
// PROPERTY: contSet/@levelSet/not.m
// PROPERTY: contSet/@levelSet/compact_.m
// PROPERTY: contSet/@levelSet/enclosePoints.m
// PROPERTY: contSet/@levelSet/lift_.m
// PROPERTY: contSet/@levelSet/representsa_.m
// PROPERTY: contSet/@levelSet/splitEquality.m
// PROPERTY: contSet/@polygon/compact_.m
// PROPERTY: contSet/@polygon/getHoles.m
// PROPERTY: contSet/@polygon/minkDiff.m
// PROPERTY: contSet/@zonoBundle/vertices_.m
// PROPERTY: contSet/@zonoBundle/representsa_.m
// PROPERTY: contSet/@capsule/ellipsoid.m
// PROPERTY: contSet/@capsule/polyZonotope.m
// PROPERTY: contSet/@taylm/getSyms.m
// PROPERTY: contSet/@taylm/getCoef.m
// PROPERTY: contSet/@taylm/getRem.m
// PROPERTY: contSet/@taylm/supportFunc_.m
// PROPERTY: contSet/@taylm/vertices_.m
// PROPERTY: matrixSet/@matZonotope/volume.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/set.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "record_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using cora::tensor::Expr;
using test::check;
using test::support;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a level set holds the point, by its own test.
bool in(const LevelSet &L, const std::vector<double> &x) {
    return L.contains(Tensor::from_data(x, {1, int64_t(x.size())})).all();
}

/// The constraint of a disc a (x0 - c)^2 + x1^2 - r^2 and a line b x0 - x1.
void level_sets(Rng &rng, const std::string &b) {
    const double a = rng.uniform(0.5, 2.0), c = rng.uniform(-0.5, 0.5), r = rng.uniform(1.0, 2.0),
                 slope = rng.uniform(-1.0, 1.0);
    const Expr x = Expr::var(0), y = Expr::var(1);
    const Expr disc = Expr(a) * (x - c) * (x - c) + y * y - r * r, line = Expr(slope) * x - y;
    const auto g = [&](double u, double v) { return a * (u - c) * (u - c) + v * v - r * r; };
    const LevelSet inside(disc, 2, CompOp::le);
    const LevelSet both({disc, disc}, 2, {CompOp::le, CompOp::lt});
    const Set compacted = both.compact("all", 1e-9);
    const LevelSet &small = compacted.as<LevelSet>();
    check(small.num_equations() == 1 && small.comp_ops()[0] == CompOp::lt,
          b + ": compact keeps the stronger of two equal constraints");
    const LevelSet complement = inside.complement();
    const Set wide = inside.lift(4, std::vector<int64_t>{3, 1});
    const LevelSet &lifted = wide.as<LevelSet>();
    const LevelSet mixed({disc, line}, 2, {CompOp::le, CompOp::eq});
    const auto [equalities, inequalities] = mixed.split_equality();
    check(equalities && inequalities && equalities->num_equations() == 1 &&
              inequalities->num_equations() == 1,
          b + ": splitEquality: one of each");
    // membership of random points against the constraints written out
    for (int k = 0; k < 100; ++k) {
        const std::vector<double> p = rng.uniform(2, -3.0, 3.0);
        const bool in_disc = g(p[0], p[1]) <= 0;
        check(in(small, p) == (g(p[0], p[1]) < 0), b + ": compact keeps the points");
        check(in(complement, p) == !in_disc, b + ": not: the other points");
        check(in(lifted, {rng.uniform(-9.0, 9.0), p[1], 0.0, p[0]}) == in_disc,
              b + ": lift: the coordinates 3 and 1");
        check(in(*inequalities, p) == in_disc, b + ": splitEquality: the inequality");
        const std::vector<double> on{p[0], slope * p[0]};
        check(in(*equalities, on) && !in(*equalities, {p[0], slope * p[0] + 0.1}),
              b + ": splitEquality: the equality");
    }
    // nowhere: exp(x) + a <= 0; everywhere: -exp(x) - a < 0
    const Expr e = Expr::function(cora::tensor::ExprOp::exp, x);
    check(LevelSet(e + a, 1, CompOp::le).representsa("emptySet") &&
              !LevelSet(x - a, 1, CompOp::le).representsa("emptySet"),
          b + ": representsa emptySet");
    check(LevelSet(Expr(0.0) - e - a, 1, CompOp::lt).representsa("fullspace") &&
              !LevelSet(x - a, 1, CompOp::le).representsa("fullspace"),
          b + ": representsa fullspace");
    // points on a random parabola are held by the fitted level set
    std::vector<double> points;
    for (int k = 0; k < 20; ++k) {
        const double u = rng.uniform(-1.0, 1.0);
        points.push_back(u);
        points.push_back(slope * u * u + c + rng.uniform(-0.1, 0.1));
    }
    const Tensor P = Tensor::from_data(points, {20, 2});
    check(LevelSet::enclose_points(P, "multiple", 2).contains(P, 1e-6).all(),
          b + ": enclosePoints holds the points");
}

/// A convex quadrilateral about (cx, cy) with corners at distance r to 2 r along the diagonals.
Polygon quadrilateral(Rng &rng, double cx, double cy, double r) {
    std::vector<double> v;
    for (const auto &[x, y] : {std::pair<int, int>{1, 1}, {-1, 1}, {-1, -1}, {1, -1}}) {
        v.push_back(cx + x * rng.uniform(r, 1.2 * r));
        v.push_back(cy + y * rng.uniform(r, 1.2 * r));
    }
    return Polygon(Tensor::from_data(v, {4, 2}));
}

/// Holes, the Minkowski difference and compact of polygons, by membership of random points.
void polygons(Rng &rng, const std::string &b) {
    const Polygon outer = quadrilateral(rng, 0.0, 0.0, 4.0);
    const Polygon one = quadrilateral(rng, -2.0, 0.0, 0.8), two = quadrilateral(rng, 2.0, 0.0, 0.8);
    const Polygon holed = outer.set_difference(one).set_difference(two);
    const std::vector<Polygon> holes = holed.get_holes();
    check(holes.size() == 2, b + ": getHoles: two holes");
    const Polygon S = quadrilateral(rng, 0.0, 0.0, 0.5);
    const Polygon D = outer.mink_diff(S);
    const std::vector<double> s = S.vertices().data();
    for (int k = 0; k < 200; ++k) {
        const std::vector<double> p = rng.uniform(2, -5.0, 5.0);
        const Tensor x = test::vec(p);
        if (holes.size() == 2) {
            const bool cut = one.contains(x).all() || two.contains(x).all();
            check((holes[0].contains(x).all() || holes[1].contains(x).all()) == cut,
                  b + ": getHoles: the cut parts");
        }
        bool fits = true;
        for (std::size_t j = 0; j + 1 < s.size(); j += 2) {
            fits = fits && outer.contains(test::vec({p[0] + s[j], p[1] + s[j + 1]})).all();
        }
        check(D.contains(x).all() == fits, b + ": minkDiff by membership");
    }
    // points on the edges of the outline are superfluous
    const std::vector<double> v = outer.vertices().data();
    std::vector<double> more;
    for (std::size_t i = 0; i < v.size(); i += 2) {
        const std::size_t j = (i + 2) % v.size();
        more.insert(more.end(), {v[i], v[i + 1], 0.5 * (v[i] + v[j]), 0.5 * (v[i + 1] + v[j + 1])});
    }
    const Polygon fine(Tensor::from_data(more, {int64_t(more.size() / 2), 2}));
    const Set compact = fine.compact("all", 1e-9);
    const Polygon &C = compact.as<Polygon>();
    check(C.vertices().size(0) <= outer.vertices().size(0), b + ": compact: fewer corners");
    for (int k = 0; k < 200; ++k) {
        const Tensor x = test::vec(rng.uniform(2, -5.0, 5.0));
        check(C.contains(x).all() == outer.contains(x).all(), b + ": compact keeps the region");
    }
}

/// Bundles of two zonotopes: the vertices lie in both and reach the common points.
void bundles(Rng &rng, const std::string &b) {
    const Zonotope Z1 = Zonotope::generate_random(rng, 2, std::nullopt, 4);
    const Zonotope Z2(Z1.center() + test::vec(rng.uniform(2, -0.2, 0.2)),
                      Z1.generators() * 0.7 + random(rng, {4, 2}) * 0.05);
    const ZonoBundle B({Z1, Z2});
    const Tensor V = B.vertices();
    for (const std::vector<double> &v : test::vertex_rows(V)) {
        check(Z1.contains(test::vec(v), "exact", 1e-8).all() &&
                  Z2.contains(test::vec(v), "exact", 1e-8).all(),
              b + ": zonoBundle vertices lie in every member");
    }
    // common points by rejection from the first member
    const Tensor points = Z1.rand_point(100, rng);
    int shared = 0;
    for (int k = 0; k < 100; ++k) {
        const Tensor x = points.slice(-2, k, k + 1).squeeze(-2);
        if (!Z2.contains(x).all()) {
            continue;
        }
        ++shared;
        const std::vector<double> p = x.data(), d = test::random_direction(rng, 2);
        check(d[0] * p[0] + d[1] * p[1] <= test::vertex_support(V, d) + 1e-8,
              b + ": zonoBundle vertices reach the common points");
    }
    check(shared > 10, b + ": the bundles meet");
    const Zonotope far(test::vec({100.0, 0.0}), Tensor::eye(2));
    const Zonotope near(test::vec({0.0, 0.0}), Tensor::eye(2));
    check(ZonoBundle({near, far}).representsa("emptySet") && !B.representsa("emptySet"),
          b + ": zonoBundle representsa emptySet");
}

/// Capsules converted: the results reach at least as far.
void round_sets(Rng &rng, const std::string &b) {
    const Tensor c = random(rng, {3}), g = random(rng, {3}) * 0.3;
    const double r = rng.uniform(0.5, 2.0);
    const Capsule ball(c, Tensor::zeros({3}), r), C(c, g, r);
    const Ellipsoid E = ball.ellipsoid();
    const PolyZonotope pz = C.poly_zonotope();
    const std::vector<double> center = c.data(), axis = g.data();
    for (int k = 0; k < 40; ++k) {
        std::vector<double> d = test::random_direction(rng, 3);
        double dc = 0, dg = 0, dd = 0;
        for (std::size_t i = 0; i < 3; ++i) {
            dc += d[i] * center[i];
            dg += d[i] * axis[i];
            dd += d[i] * d[i];
        }
        const double reach = dc + r * std::sqrt(dd);
        check(test::close(support(E, d), reach), b + ": the ellipsoid of a ball");
        check(support(pz, d) >= reach + std::abs(dg) - 1e-9, b + ": capsule polyZonotope");
    }
}

/// Taylor models of f(a, c) = a c + sin(a) over a random box: the polynomial and the remainder
/// enclose the values, the support function and the vertices the points (f, a).
void taylor_models(Rng &rng, const std::string &b) {
    const std::vector<double> lo = rng.uniform(2, -1.0, 0.0), width = rng.uniform(2, 0.2, 1.0);
    const std::vector<Taylm> x = Taylm::from_interval(
        Interval(test::vec(lo), test::vec({lo[0] + width[0], lo[1] + width[1]})), 4);
    const std::vector<Taylm> T = {x[0] * x[1] + x[0].sin(), x[0]};
    const std::array<double, 2> rem = T[0].remainder();
    const Expr syms = T[0].get_syms();
    const Tensor V = Taylm::vertices(T);
    // values of f at random points of the box
    for (int k = 0; k < 50; ++k) {
        const std::vector<double> s = rng.uniform(2, -1.0, 1.0);
        const double a = lo[0] + (s[0] + 1) / 2 * width[0], c = lo[1] + (s[1] + 1) / 2 * width[1];
        const double f = a * c + std::sin(a);
        double by_hand = 0;
        for (const auto &[monomial, coefficient] : T[0].get_coef()) {
            by_hand += coefficient * std::pow(s[0], monomial[0]) * std::pow(s[1], monomial[1]);
        }
        for (const double p : {syms.eval(s), by_hand}) {
            check(f >= p + rem[0] - 1e-9 && f <= p + rem[1] + 1e-9,
                  b + ": taylm: polynomial and remainder enclose the value");
        }
        const std::vector<double> d = test::random_direction(rng, 2);
        const double value = d[0] * f + d[1] * a;
        check(value <= Taylm::support_function(T, test::vec(d)) + 1e-9, b + ": taylm supportFunc");
        check(value <= test::vertex_support(V, d) + 1e-9, b + ": taylm vertices");
    }
}

/// The determinant by elimination with row pivoting.
double determinant(std::vector<std::vector<double>> A) {
    double det = 1.0;
    for (std::size_t i = 0; i < A.size(); ++i) {
        std::size_t p = i;
        for (std::size_t r = i + 1; r < A.size(); ++r) {
            p = std::abs(A[r][i]) > std::abs(A[p][i]) ? r : p;
        }
        if (p != i) {
            std::swap(A[p], A[i]);
            det = -det;
        }
        det *= A[i][i];
        for (std::size_t r = i + 1; r < A.size(); ++r) {
            const double f = A[r][i] / A[i][i];
            for (std::size_t j = i; j < A.size(); ++j) {
                A[r][j] -= f * A[i][j];
            }
        }
    }
    return det;
}

/// The volume of a matrix zonotope is that of its stacked generators: 2^n times the sum of |det|
/// over every n of them.
void matrix_volume(Rng &rng, const std::string &b) {
    const Tensor G = random(rng, {5, 2, 2}) * 0.2;
    const std::vector<double> g = G.data();
    double sum = 0;
    for (std::size_t skip = 0; skip < 5; ++skip) {
        std::vector<std::vector<double>> A;
        for (std::size_t k = 0; k < 5; ++k) {
            if (k != skip) {
                A.emplace_back(g.begin() + std::ptrdiff_t(4 * k),
                               g.begin() + std::ptrdiff_t(4 * k + 4));
            }
        }
        sum += std::abs(determinant(A));
    }
    const double volume = Zonotope::matrix(random(rng, {2, 2}), G).volume().item();
    check(test::close(volume, 16.0 * sum, 1e-8), b + ": matZonotope volume");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(22);
        for (int k = 0; k < 3; ++k) {
            level_sets(rng, b);
            polygons(rng, b);
            bundles(rng, b);
            round_sets(rng, b);
            taylor_models(rng, b);
            matrix_volume(rng, b);
        }
    });
    return test::finish("cont_set operations property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

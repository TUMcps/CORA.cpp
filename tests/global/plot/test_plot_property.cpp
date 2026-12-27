// test_plot_property - what plot draws holds the random points of the set it draws

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner, Matthias Althoff
// CORA: contSet/@conZonotope/plot.m
// PROPERTY: contSet/@conZonotope/plot.m
// PROPERTY: contSet/@conZonotope/plotZono.m
// PROPERTY: contSet/@polytope/plotHalfspaces.m
// PROPERTY: contSet/@levelSet/plot.m
// PROPERTY: contSet/@probZonotope/plot.m
// PROPERTY: contSet/@probZonotope/singleGenPlot.m
// PROPERTY: contSet/@taylm/plot.m
// PROPERTY: discrDynamics/@partition/plot.m
// PROPERTY: contSet/@conPolyZono/plot3D.m
// PROPERTY: contSet/@polyZonotope/plot3D.m
// PROPERTY: matrixSet/@intervalMatrix/plot.m
// PROPERTY: matrixSet/@matPolytope/plot.m
// PROPERTY: matrixSet/@matZonotope/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/global/expr.h"
#include "cora/global/geometry.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "record_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::plotting;
using cora::tensor::Expr;
using test::check;
using test::vec;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether (x, y) is inside one of the outlines or within tol of its boundary.
bool covered(const std::vector<Outline> &outlines, double x, double y, double tol) {
    for (const Outline &p : outlines) {
        bool inside = false;
        for (std::size_t i = 0, j = p.size() - 1; i < p.size(); j = i++) {
            const Point a = p[j], e = {p[i][0] - a[0], p[i][1] - a[1]};
            const double length = e[0] * e[0] + e[1] * e[1];
            const double t =
                length > 0 ? std::clamp(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / length, 0.0, 1.0)
                           : 0.0;
            if (std::hypot(x - a[0] - t * e[0], y - a[1] - t * e[1]) <= tol) {
                return true;
            }
            if ((p[i][1] > y) != (a[1] > y) && x < a[0] + (y - a[1]) / e[1] * e[0]) {
                inside = !inside;
            }
        }
        if (inside) {
            return true;
        }
    }
    return false;
}

/// Every row of points (N, 2) is covered by the outlines.
void holds_points(const std::vector<Outline> &outlines, const Tensor &points,
                  const std::string &what, double tol = 1e-6) {
    const std::vector<double> x = points.data();
    check(!outlines.empty() && !x.empty(), what + ": something is drawn and sampled");
    for (std::size_t k = 0; k + 1 < x.size(); k += 2) {
        if (!covered(outlines, x[k], x[k + 1], tol)) {
            check(false, what + ": the drawing holds the point " + std::to_string(x[k]) + ", " +
                             std::to_string(x[k + 1]));
            return;
        }
    }
}

/// Every corner of the drawing is a point of the set: nothing larger is drawn.
void corners_belong(const std::vector<Outline> &outlines, const ContSet &S,
                    const std::string &what) {
    for (const Outline &o : outlines) {
        for (const Point &p : o) {
            check(S.contains(vec({p[0], p[1]}), "exact", 1e-6).all(), what + ": a corner of it");
        }
    }
}

/// The plots of constrained zonotopes and Taylor models.
void plane_sets(Rng &rng, const std::string &b) {
    const Zonotope Z(random(rng, {2}), random(rng, {4, 2}));
    // one constraint that the point of factors 0.2 satisfies
    const Tensor A = random(rng, {1, 4});
    const Tensor rhs = A.matmul(Tensor::from_data({0.2, 0.2, 0.2, 0.2}, {4, 1})).reshape({1});
    const ConZonotope C(Z.center(), Z.generators(), A, rhs);
    Figure one, both;
    plot(one, C);
    holds_points(one.layers().at(0).polygons, C.rand_point(100, rng), b + ": conZonotope");
    corners_belong(one.layers().at(0).polygons, C, b + ": conZonotope");
    plot_zono(both, C);
    check(both.layers().size() == 2, b + ": plot_zono draws the zonotope and the set");
    holds_points(both.layers().at(0).polygons, Z.rand_point(100, rng), b + ": plotZono, zonotope");
    holds_points(both.layers().at(1).polygons, C.rand_point(100, rng), b + ": plotZono, set");
    corners_belong(both.layers().at(0).polygons, Z, b + ": plotZono, zonotope");
    corners_belong(both.layers().at(1).polygons, C, b + ": plotZono, set");
    // the box of two Taylor models is that of their ranges
    const Tensor inf = random(rng, {2}), sup = inf + random(rng, {2}).abs();
    const Interval I(inf, sup);
    Figure box;
    plot(box, Taylm::from_interval(I));
    holds_points(box.layers().at(0).polygons, I.rand_point(100, rng), b + ": taylm");
    const std::vector<double> lo = inf.data(), hi = sup.data();
    for (const Point &p : box.layers().at(0).polygons.at(0)) {
        check(p[0] >= lo[0] - 1e-9 && p[0] <= hi[0] + 1e-9 && p[1] >= lo[1] - 1e-9 &&
                  p[1] <= hi[1] + 1e-9,
              b + ": taylm: nothing outside the box");
    }
}

/// Halfspaces are drawn as their rows, level sets as the region of their constraint.
void regions(Rng &rng, const std::string &b) {
    const Tensor A = random(rng, {3, 2}), rhs = random(rng, {3}).abs();
    Figure halfspaces;
    plot_halfspaces(halfspaces, Polytope(A, rhs));
    check(halfspaces.layers().size() == 3, b + ": plotHalfspaces: one layer a row");
    const std::vector<double> a = A.data(), d = rhs.data();
    for (std::size_t i = 0; i < 3; ++i) {
        const Figure::Row row = halfspaces.layers().at(i).rows.at(0);
        for (int k = 0; k < 20; ++k) {
            const double x = rng.uniform(-9.0, 9.0), y = rng.uniform(-9.0, 9.0);
            check((row.a[0] * x + row.a[1] * y <= row.b) ==
                      (a[2 * i] * x + a[2 * i + 1] * y <= d[i]),
                  b + ": plotHalfspaces: the side of row " + std::to_string(i));
        }
    }
    // a disc of random center and radius
    const double cx = rng.uniform(-2.0, 2.0), cy = rng.uniform(-2.0, 2.0),
                 r = rng.uniform(1.0, 3.0);
    const Expr x = Expr::var(0), y = Expr::var(1);
    const LevelSet disc((x - cx) * (x - cx) + (y - cy) * (y - cy) - r * r, 2, CompOp::le);
    Figure fig;
    fig.xlim = {cx - 4.0, cx + 4.0};
    fig.ylim = {cy - 4.0, cy + 4.0};
    plot(fig, disc);
    std::vector<double> points;
    for (int k = 0; k < 100; ++k) {
        const double t = rng.uniform(0.0, 2 * std::numbers::pi), s = rng.uniform(0.0, 0.95 * r);
        points.push_back(cx + s * std::cos(t));
        points.push_back(cy + s * std::sin(t));
    }
    holds_points(fig.layers().at(0).polygons, Tensor::from_data(points, {100, 2}), b + ": levelSet",
                 0.05);
    for (const Outline &o : fig.layers().at(0).polygons) {
        for (const Point &p : o) {
            check(std::hypot(p[0] - cx, p[1] - cy) <= r + 0.01, b + ": levelSet: inside the disc");
        }
    }
}

/// The surface of a probabilistic zonotope lies above the Gaussian density of every mean.
void densities(Rng &rng, const std::string &b) {
    const Tensor c = random(rng, {2}), G = random(rng, {2, 2}) * 0.1;
    const Tensor g({{rng.uniform(0.5, 1.5), 0.2}, {0.1, rng.uniform(0.5, 1.5)}});
    const Tensor S = g.matmul(g.matrix_transpose());
    const Tensor Sigma = (S + S.matrix_transpose()) * 0.5;
    const ProbZonotope P = ProbZonotope::from_covariance(Zonotope(c, G), Sigma, 2.0);
    Figure fig;
    plot(fig, P);
    const std::vector<double> s = Sigma.data(), mean = c.data(), gen = G.data();
    const double det = s[0] * s[3] - s[1] * s[2];
    double highest = 0;
    int faces = 0;
    for (const auto &face : fig.layers().at(0).faces) {
        for (const Point3 &p : face) {
            // the density of the mean c + beta G at the vertex
            const double beta = rng.uniform(-1.0, 1.0), gamma = rng.uniform(-1.0, 1.0);
            const double u = p[0] - mean[0] - beta * gen[0] - gamma * gen[2],
                         v = p[1] - mean[1] - beta * gen[1] - gamma * gen[3];
            const double q = (s[3] * u * u - 2 * s[1] * u * v + s[0] * v * v) / det;
            const double pdf = std::exp(-0.5 * q) / (2 * std::numbers::pi * std::sqrt(det));
            check(p[2] >= pdf * (1.0 - 1e-6), b + ": the density surface encloses every mean");
            highest = std::max(highest, p[2]);
        }
        ++faces;
    }
    check(faces > 0 && highest <= 1.0 / (2 * std::numbers::pi * std::sqrt(det)) * (1.0 + 1e-6),
          b + ": the surface is no higher than the peak");
    // two independent coordinates: the longest generator is the one of the larger deviation
    const double s1 = rng.uniform(1.0, 2.0), s2 = 0.5 * s1;
    Figure ridge;
    plot_single_gen(ridge,
                    ProbZonotope::from_covariance(Zonotope(c, Tensor::zeros({0, 2})),
                                                  Tensor({{s2 * s2, 0.0}, {0.0, s1 * s1}}), 2.0),
                    "mesh");
    for (const auto &segment : ridge.layers().at(0).faces) {
        for (const Point3 &p : segment) {
            const double t = p[1] - mean[1];
            const double pdf =
                std::exp(-0.5 * t * t / (s1 * s1)) / (s1 * std::sqrt(2 * std::numbers::pi));
            check(std::abs(p[0] - mean[0]) <= 1e-9 && test::close(p[2], pdf, 1e-9),
                  b + ": singleGenPlot: the density along the longest generator");
        }
    }
}

/// The cells of a partition cover its box and nothing else.
void partitions(Rng &rng, const std::string &b) {
    const Tensor inf = random(rng, {2}), sup = inf + random(rng, {2}).abs() + 1.0;
    const Interval I(inf, sup);
    Figure fig;
    plot(fig, dynamics::Partition(I, {3, 4}));
    std::vector<Outline> cells;
    for (const Figure::Layer &layer : fig.layers()) {
        cells.insert(cells.end(), layer.polygons.begin(), layer.polygons.end());
    }
    check(cells.size() == 12, b + ": partition: a polygon per cell");
    holds_points(cells, I.rand_point(200, rng), b + ": partition");
    const std::vector<double> lo = inf.data(), hi = sup.data();
    for (const Outline &o : cells) {
        for (const Point &p : o) {
            check(p[0] >= lo[0] - 1e-9 && p[0] <= hi[0] + 1e-9 && p[1] >= lo[1] - 1e-9 &&
                      p[1] <= hi[1] + 1e-9,
                  b + ": partition: nothing outside the box");
        }
    }
}

/// The points c + G_i a1^{E_i1} a2^{E_i2} of random factors, with a2 = a1 if `tied`.
std::vector<double> polynomial_points(const std::vector<double> &c, const std::vector<double> &G,
                                      const Exponents &E, bool tied, Rng &rng) {
    std::vector<double> x;
    for (int k = 0; k < 100; ++k) {
        const double a1 = rng.uniform(-1.0, 1.0), a2 = tied ? a1 : rng.uniform(-1.0, 1.0);
        for (std::size_t i = 0; i < 3; ++i) {
            double value = c[i];
            for (std::size_t g = 0; g < E.size(); ++g) {
                value += G[3 * g + i] * std::pow(a1, E[g][0]) * std::pow(a2, E[g][1]);
            }
            x.push_back(value);
        }
    }
    return x;
}

/// The faces of the splits of a set drawn in space reach as far as its points x (N, 3) in every
/// direction.
template <class S>
void in_space(const S &set, const std::vector<double> &x, Rng &rng, const std::string &what) {
    Figure fig;
    plot_splits(fig, set, 2, {0, 1, 2});
    check(fig.dimension == 3, what + ": a figure in space");
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, 3);
        double drawn = -HUGE_VAL, sampled = -HUGE_VAL;
        for (const Figure::Layer &layer : fig.layers()) {
            for (const auto &face : layer.faces) {
                for (const Point3 &p : face) {
                    drawn = std::max(drawn, d[0] * p[0] + d[1] * p[1] + d[2] * p[2]);
                }
            }
        }
        for (std::size_t i = 0; i + 2 < x.size(); i += 3) {
            sampled = std::max(sampled, d[0] * x[i] + d[1] * x[i + 1] + d[2] * x[i + 2]);
        }
        check(drawn >= sampled - 1e-6, what + ": the drawing reaches the points");
    }
}

/// Polynomial zonotopes in space, constrained or not.
void polynomial_sets(Rng &rng, const std::string &b) {
    const Tensor c = random(rng, {3}), G = random(rng, {4, 3}), none = Tensor::zeros({0, 3});
    const Exponents E{{1, 0}, {0, 1}, {2, 0}, {1, 1}};
    in_space(PolyZonotope(c, G, none, E, {1, 2}),
             polynomial_points(c.data(), G.data(), E, false, rng), rng,
             b + ": polyZonotope plot3D");
    // a constraint a1 - a2 = 0
    const ConPolyZono cpz(c, G, E, Tensor({{1.0, -1.0}}), vec({0.0}), Exponents{{1, 0}, {0, 1}},
                          none, {1, 2});
    in_space(cpz, polynomial_points(c.data(), G.data(), E, true, rng), rng,
             b + ": conPolyZono plot3D");
}

/// Matrix sets on the entries (0, 0) and (1, 1): the drawing holds those entries of random members.
void matrix_sets(Rng &rng, const std::string &b) {
    const Tensor C = random(rng, {2, 2}), G = random(rng, {3, 2, 2}), W = random(rng, {4, 2, 2});
    const auto entries = [](const Tensor &points) {
        const std::vector<double> x = points.data();
        std::vector<double> picked;
        for (std::size_t k = 0; k + 3 < x.size(); k += 4) {
            picked.push_back(x[k]);
            picked.push_back(x[k + 3]);
        }
        return Tensor::from_data(picked, {int64_t(picked.size() / 2), 2});
    };
    // an interval matrix is drawn as the matrix polytope of its corners
    const auto drawn = [&](const ContSet &S, const Tensor &points, const std::string &what) {
        Figure fig;
        plot(fig, S, {0, 3});
        holds_points(fig.layers().at(0).polygons, entries(points), b + what);
    };
    const Zonotope Z = Zonotope::matrix(C, G);
    drawn(Z, Z.rand_point(100, rng), ": matZonotope");
    const Interval I = Interval::matrix(C, C + random(rng, {2, 2}).abs());
    drawn(I.mat_polytope(), I.rand_point(100, rng), ": intervalMatrix");
    const Polytope P = Polytope::matrix(W);
    drawn(P, P.rand_point(100, rng), ": matPolytope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(18);
        for (int k = 0; k < 2; ++k) {
            plane_sets(rng, b);
            regions(rng, b);
            densities(rng, b);
            partitions(rng, b);
            polynomial_sets(rng, b);
            matrix_sets(rng, b);
        }
    });
    return test::finish("plot property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

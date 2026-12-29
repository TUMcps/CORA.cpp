// test_cont_set_rows_property - single functions of several set classes on random data
//
// A capsule and an ellipsoid have the support of their data, the empty ellipsoid is empty, the rank
// is that of the factors, the text and the JSON of an interval hold its bounds, a level set prints
// every constraint, a matrix polytope represents what its vertices do, the vertex candidates of a
// constrained zonotope attain its support, a compacted polytope is the same set, the volume of a
// polynomial zonotope of unit exponents is that of the zonotope, the identifiers of a Jacobian must
// cover the factors and the density of a probabilistic zonotope is the Gaussian one.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: M. Althoff, V. Gassmann, N. Kochdumper, M. Wetzlinger, T. Ladner
// CORA: contSet/@capsule/capsule.m
// CORA: contSet/@capsule/isnan.m
// CORA: contSet/@ellipsoid/ellipsoid.m
// CORA: contSet/@ellipsoid/empty.m
// CORA: contSet/@ellipsoid/rank.m
// CORA: contSet/@interval/string.m
// CORA: contSet/@interval/jsonencode.m
// CORA: contSet/@levelSet/display.m
// CORA: matrixSet/@matPolytope/representsa.m
// CORA: contSet/@conZonotope/private/priv_potVertices.m
// CORA: contSet/@polytope/private/priv_copyProperties.m
// CORA: contSet/@polyZonotope/volume_.m
// CORA: contSet/@polyZonotope/private/priv_checkDiffParamIds.m
// CORA: contSet/@probZonotope/private/priv_gaussian.m
// PROPERTY: contSet/@capsule/capsule.m
// PROPERTY: contSet/@capsule/isnan.m
// PROPERTY: contSet/@ellipsoid/ellipsoid.m
// PROPERTY: contSet/@ellipsoid/empty.m
// PROPERTY: contSet/@ellipsoid/rank.m
// PROPERTY: contSet/@interval/string.m
// PROPERTY: contSet/@interval/jsonencode.m
// PROPERTY: contSet/@levelSet/display.m
// PROPERTY: matrixSet/@matPolytope/representsa.m
// PROPERTY: contSet/@conZonotope/private/priv_potVertices.m
// PROPERTY: contSet/@polytope/private/priv_copyProperties.m
// PROPERTY: contSet/@polyZonotope/volume_.m
// PROPERTY: contSet/@polyZonotope/private/priv_checkDiffParamIds.m
// PROPERTY: contSet/@probZonotope/private/priv_gaussian.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/ellipsoid/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;
using test::close;
using test::raises;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

double dot(const Vector &a, const Vector &b) {
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// The support of a capsule is d'c + |d'g| + r |d|.
void capsules_have_the_support_of_their_data() {
    Rng rng(81);
    for (int t = 0; t < 12; ++t) {
        const std::size_t n = std::size_t(1 + t % 4);
        const Vector c = rng.uniform(n, -2, 2), g = rng.uniform(n, -1, 1);
        const double r = rng.uniform(0, 1.5);
        const Capsule C(vec(c), vec(g), r), point(vec(c)), segment(vec(c), vec(g));
        const Vector d = rng.normal(n, 1.0);
        const double base = dot(d, c), along = std::abs(dot(d, g)), norm = std::sqrt(dot(d, d));
        check(close(C.support_function(vec(d)).item(), base + along + r * norm, 1e-12),
              "capsule: centre, segment and radius");
        check(close(segment.support_function(vec(d)).item(), base + along, 1e-12) &&
                  close(point.support_function(vec(d)).item(), base, 1e-12),
              "capsule: without radius, and without segment");
        check(C.dim() == int64_t(n) && !C.isnan() && close(C.c(), c) && close(C.generator(), g),
              "capsule: its parts; it holds no NaN");
    }
    check(raises([] { Capsule(vec({0, 0}), vec({1})); }, Error::wrong_input_in_constructor),
          "capsule: a generator of another size");
    check(raises([] { Capsule(vec({0}), vec({1}), -1.0); }, Error::wrong_value),
          "capsule: a negative radius");
}

/// An ellipsoid {q + Q^(1/2) b} has the support d'q + sqrt(d'Qd); Q = sum of r outer products has
/// the rank r.
void ellipsoids_have_the_support_and_rank_of_their_factors() {
    Rng rng(82);
    for (int t = 0; t < 12; ++t) {
        const std::size_t n = std::size_t(2 + t % 3), r = std::size_t(1 + t % 2);
        const Vector q = rng.uniform(n, -2, 2), F = rng.uniform(n * r, -1, 1),
                     d = rng.normal(n, 1.0);
        Vector Q(n * n, 0.0);
        double form = 0;
        for (std::size_t k = 0; k < r; ++k) {
            double along = 0;
            for (std::size_t i = 0; i < n; ++i) {
                along += d[i] * F[i * r + k];
                // Q = F F', of rank r
                for (std::size_t j = 0; j < n; ++j) {
                    Q[i * n + j] += F[i * r + k] * F[j * r + k];
                }
            }
            form += along * along;
        }
        const Tensor Qt = Tensor::from_data(Q, {int64_t(n), int64_t(n)});
        const Ellipsoid E(vec(q), Qt), centred(Qt);
        check(close(E.support_function(vec(d)).item(), dot(d, q) + std::sqrt(form), 1e-9) &&
                  close(centred.support_function(vec(d)).item(), std::sqrt(form), 1e-9),
              "ellipsoid: the support of q and Q");
        check(priv_rank(Qt, 1e-10).item() == double(r), "rank: the number of independent factors");
        const Ellipsoid none = Ellipsoid::empty(int64_t(n));
        check(none.dim() == int64_t(n) && none.representsa("emptySet") &&
                  !E.representsa("emptySet"),
              "ellipsoid: the empty one");
    }
}

/// The text and the JSON object of an interval hold its bounds; a level set prints a line per
/// constraint with its comparison.
void records_hold_the_data() {
    Rng rng(83);
    for (int t = 0; t < 8; ++t) {
        const std::size_t n = std::size_t(2 + t % 3);
        const Vector lo = rng.uniform(n, -2, 0), hi = rng.uniform(n, 0.5, 2);
        const Interval I(vec(lo), vec(hi));
        const Json j = Json::parse(to_json(I));
        check(j.at("type").text == "Interval" &&
                  j.at("summary").text == "dimension " + std::to_string(n),
              "jsonencode: the class and the dimension");
        const std::string text = display(I);
        for (std::size_t i = 0; i < n; ++i) {
            // the JSON numbers are the bounds, bit for bit
            check(j.at("fields").at("inf")[i].number() == lo[i] &&
                      j.at("fields").at("sup")[i].number() == hi[i],
                  "jsonencode: the bounds");
            // the text has five significant digits
            for (const double bound : {lo[i], hi[i]}) {
                char shown[32];
                std::snprintf(shown, sizeof shown, "%.5g", bound);
                check(text.find(shown) != std::string::npos, "string: a bound in the text");
            }
        }
        // a level set with 1 to 3 constraints
        const int count = 1 + t % 3;
        const std::vector<CompOp> ops{CompOp::eq, CompOp::lt, CompOp::le};
        const std::vector<std::string> marks{"== 0", "< 0", "<= 0"};
        std::vector<Expr> f;
        std::vector<CompOp> used;
        for (int k = 0; k < count; ++k) {
            f.push_back(Expr::var(k % 2) - double(k));
            used.push_back(ops[std::size_t((k + t) % 3)]);
        }
        const std::string shown = display(LevelSet(f, 2, used));
        for (int k = 0; k < count; ++k) {
            check(shown.find("f" + std::to_string(k + 1) + "(x) " +
                             marks[std::size_t((k + t) % 3)]) != std::string::npos,
                  "display: a constraint with its comparison");
        }
    }
}

/// A matrix polytope is a point if its vertices agree, the origin if they are 0.
void matrix_polytopes_represent_their_vertices() {
    Rng rng(84);
    for (int t = 0; t < 8; ++t) {
        const int64_t r = 1 + t % 2, c = 1 + t % 3;
        const Vector W = rng.uniform(std::size_t(r * c), 0.5, 2);
        Vector twice = W;
        twice.insert(twice.end(), W.begin(), W.end());
        Vector two = twice;
        two.back() += 0.5;
        const Polytope same = Polytope::matrix(Tensor::from_data(twice, {2, r, c}));
        const Polytope other = Polytope::matrix(Tensor::from_data(two, {2, r, c}));
        check(same.representsa("point") && !other.representsa("point"),
              "representsa: a point only of equal vertices");
        check(!same.representsa("origin") &&
                  Polytope::matrix(Tensor::zeros({2, r, c})).representsa("origin"),
              "representsa: the origin only of zeros");
        check(!same.representsa("emptySet"), "representsa: not empty");
    }
}

/// The vertex candidates lie in the constrained zonotope and attain its support.
void vertex_candidates_attain_the_support() {
    Rng rng(85);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 2, h = 3 + t % 2;
        const Vector c = rng.uniform(std::size_t(n), -1, 1),
                     G = rng.uniform(std::size_t(n * h), -1, 1),
                     A = rng.uniform(std::size_t(h), -1, 1), b = rng.uniform(std::size_t(h), -1, 1);
        const ConZonotope cz(vec(c), Tensor::from_data(G, {h, n}), Tensor::from_data(A, {1, h}),
                             vec({0.5 * dot(A, b)}));
        const Tensor V = priv_vertex_candidates(cz);
        check(V.size(0) == n && V.size(1) > 0, "potVertices: points of the dimension");
        const Vector v = V.data();
        const std::size_t K = std::size_t(V.size(1));
        // every candidate lies in the set
        for (std::size_t k = 0; k < K; ++k) {
            check(cz.contains(vec({v[k], v[K + k]}), "exact", 1e-8).all(),
                  "potVertices: a candidate lies in the set");
        }
        for (int s = 0; s < 4; ++s) {
            const Vector d = rng.normal(2, 1.0);
            double most = -1e300;
            for (std::size_t k = 0; k < K; ++k) {
                most = std::max(most, d[0] * v[k] + d[1] * v[K + k]);
            }
            check(close(most, cz.support_function(vec(d)).item(), 1e-7),
                  "potVertices: the support is attained");
        }
    }
}

/// A compacted polytope is the same set and keeps what is known of it.
void compacted_polytopes_are_the_same_set() {
    Rng rng(86);
    for (int t = 0; t < 8; ++t) {
        const int64_t n = 2 + t % 2;
        // a box with a redundant row
        const Vector hi = rng.uniform(std::size_t(n), 0.5, 2);
        const Tensor E = Tensor::eye(n);
        const Tensor A = Tensor::concat({E, E * -1.0, Tensor::ones({1, n})}, 0);
        const Tensor b = Tensor::concat({vec(hi), vec(hi), vec({100.0})}, 0);
        const Polytope P(A, b), Q = P.compact();
        check(Q.A().size(0) == 2 * n && P.A().size(0) == 2 * n + 1, "compact: the row is gone");
        for (int s = 0; s < 4; ++s) {
            const Vector d = rng.normal(std::size_t(n), 1.0);
            check(close(Q.support_function(vec(d)).item(), P.support_function(vec(d)).item(), 1e-9),
                  "copyProperties: the same set");
        }
        check(Q.dim() == n && !Q.representsa("emptySet") && !Q.representsa("fullspace"),
              "copyProperties: what is known of it");
    }
}

/// With unit exponents the polynomial zonotope is the zonotope: its area is 4 sum |det(g_i g_j)|.
/// A Jacobian needs every factor once.
void polynomial_zonotope_areas_and_identifiers() {
    Rng rng(87);
    for (int t = 0; t < 8; ++t) {
        // the volume is exact for no more factors than dimensions
        const std::size_t h = 2;
        const Vector G = rng.uniform(2 * h, -1, 1);
        Exponents E(h, std::vector<int>(h, 0));
        std::vector<int64_t> id;
        for (std::size_t i = 0; i < h; ++i) {
            E[i][i] = 1;
            id.push_back(int64_t(i) + 1);
        }
        const PolyZonotope pz(vec({0.0, 0.0}), Tensor::from_data(G, {int64_t(h), 2}),
                              Tensor::zeros({0, 2}), E, id);
        double area = 0;
        // each pair of generators spans a parallelogram
        for (std::size_t i = 0; i < h; ++i) {
            for (std::size_t j = i + 1; j < h; ++j) {
                area += 4 * std::abs(G[2 * i] * G[2 * j + 1] - G[2 * i + 1] * G[2 * j]);
            }
        }
        check(close(pz.volume().data()[0], area, 1e-9), "volume_: the area of the zonotope");
        const auto J = pz.jacobian_handle();
        check(J.size() == 2 && J[0].size() == h, "checkDiffParamIds: all factors by default");
        const std::vector<int64_t> head(id.begin(), id.end() - 1);
        check(pz.jacobian_handle(head, {id.back()})[0].size() == h - 1,
              "checkDiffParamIds: variables and parameters");
        check(raises([&] { pz.jacobian_handle(head); }, Error::wrong_value),
              "checkDiffParamIds: a factor is missing");
        check(raises([&] { pz.jacobian_handle(id, {id.front()}); }, Error::wrong_value),
              "checkDiffParamIds: a factor twice");
    }
}

/// Without uncertain means the density at x is that of N(c, g'g).
void densities_are_gaussian() {
    Rng rng(88);
    for (int t = 0; t < 8; ++t) {
        const Vector c = rng.uniform(2, -1, 1), g = rng.uniform(6, -0.5, 0.5);
        const ProbZonotope P(Zonotope(vec(c), Tensor::zeros({0, 2})), Tensor::from_data(g, {3, 2}));
        double a = 0, b = 0, d = 0;
        for (std::size_t k = 0; k < 3; ++k) {
            a += g[2 * k] * g[2 * k];
            b += g[2 * k] * g[2 * k + 1];
            d += g[2 * k + 1] * g[2 * k + 1];
        }
        const double det = a * d - b * b;
        const auto [X, Y, V] = P.enclosing_probability(3.0, {0, 1});
        const Vector x = X.data(), y = Y.data(), v = V.data();
        bool gaussian = x.size() == 400;
        for (std::size_t k = 0; k < x.size(); ++k) {
            const double u = x[k] - c[0], w = y[k] - c[1];
            const double q = (d * u * u - 2 * b * u * w + a * w * w) / det;
            const double want = std::exp(-0.5 * q) / (2 * std::numbers::pi * std::sqrt(det));
            gaussian = gaussian && close(v[k], want, 1e-9);
        }
        check(gaussian, "gaussian: the density at the grid points");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    capsules_have_the_support_of_their_data();
    ellipsoids_have_the_support_and_rank_of_their_factors();
    records_hold_the_data();
    matrix_polytopes_represent_their_vertices();
    vertex_candidates_attain_the_support();
    compacted_polytopes_are_the_same_set();
    polynomial_zonotope_areas_and_identifiers();
    densities_are_gaussian();
    return test::finish("cont_set rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

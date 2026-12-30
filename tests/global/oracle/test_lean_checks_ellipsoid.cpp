// test_lean_checks_ellipsoid - the answers of Ellipsoid that CORALean checks
//
// radius, norm, ellipsoid_norm, distance to points and to a hyperplane, generators, volume, rank,
// intersect_strip (both variants), level_set and polygon: CORA.cpp answers through a
// decomposition, and the oracle's check of the answer, exact over the rationals, says yes on it
// and no on a wrong one.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@ellipsoid/radius.m [checked]
// ORACLE: contSet/@ellipsoid/norm_.m [checked]
// ORACLE: contSet/@ellipsoid/ellipsoidNorm.m [checked]
// ORACLE: contSet/@ellipsoid/distance.m [one-sided]
// ORACLE: contSet/@ellipsoid/generators.m [checked]
// ORACLE: contSet/@ellipsoid/volume_.m [checked]
// ORACLE: contSet/@ellipsoid/rank.m [checked]
// ORACLE: contSet/@ellipsoid/intersectStrip.m [checked]
// ORACLE: contSet/@ellipsoid/levelSet.m [checked]
// ORACLE: contSet/@ellipsoid/polygon.m [checked]
// ORACLE: contSet/@contSet/volume.m [one-sided]
// ORACLE: contSet/@contSet/volume_.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "sets/ellipsoid/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An ellipsoid of dimension n with an interior.
Ellipsoid aux_proper(oracle::Random &rnd, int64_t n) {
    const Tensor A = rnd.matrix(n, n) + Tensor::eye(n);
    return {rnd.point(n), A.matmul(A.matrix_transpose()) + Tensor::eye(n) * 0.1};
}

/// The request with the shape matrix of E.
Json aux_shape(const Ellipsoid &E) { return request(E.dim()).set("Q", rows(E.Q())); }

/// The eigenvectors of Q as rows, those above t (V) and the others (W).
std::pair<Json, Json> aux_split(const Tensor &Q, double t) {
    const auto [w, U] = Q.eigh();
    const std::vector<double> values = w.data();
    const Tensor R = U.matrix_transpose();
    std::vector<std::vector<double>> above, below;
    for (int64_t i = 0; i < Q.size(0); ++i) {
        (values[std::size_t(i)] > t ? above : below).push_back(R.slice(0, i, i + 1).data());
    }
    return {lean::wire_rows(above), lean::wire_rows(below)};
}


// Radius, norms and distances ---------------------------------------------------------------------

void aux_radius(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 4}) {
        const Ellipsoid E = aux_proper(rnd, n);
        const auto U = E.Q().eigh().second;
        const Json v = vec(U.slice(1, n - 1, n));
        const double r = E.semi_axes(1).data()[0];
        const auto ask = [&](double value) {
            return aux_shape(E).set("r", num(value)).set("v", v);
        };
        yes("radius", "ellipsoid.checkRadius", ask(r));
        no("a radius too small", "ellipsoid.checkRadius", ask(r * (1 - 1e-5)));
        no("a radius too large", "ellipsoid.checkRadius", ask(r * (1 + 1e-5)));
        // the norm is that of the centered ellipsoid
        const Ellipsoid C(E.Q());
        const double value = C.norm().data()[0];
        yes("norm", "ellipsoid.checkRadius", ask(value));
        no("a wrong norm", "ellipsoid.checkRadius", ask(value * 1.001));
    }
}

void aux_norms(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 4}) {
        const Ellipsoid E = aux_proper(rnd, n);
        const Tensor p = rnd.point(n);
        const double v = E.ellipsoid_norm(p).data()[0];
        const auto norm = [&](double value) {
            return aux_shape(E).set("p", vec(p)).set("value", num(value)).set("form", "norm");
        };
        yes("ellipsoid_norm", "ellipsoid.checkQuadForm", norm(v));
        no("a wrong norm", "ellipsoid.checkQuadForm", norm(v * 1.0001));
        // the points inside and outside
        for (const double scale : {0.1, 3.0}) {
            const Tensor x = E.q() + p * scale;
            const double d = E.distance(x).data()[0];
            const std::vector<double> xs = x.data(), qs = E.q().data();
            std::vector<double> offset(xs.size());
            for (std::size_t i = 0; i < xs.size(); ++i) {
                offset[i] = xs[i] - qs[i];
            }
            // the distance, right and wrong; the offset in floats is within the tolerance
            const auto dist = [&](double value) {
                return aux_shape(E)
                    .set("p", vec(offset))
                    .set("value", num(value))
                    .set("form", "distance");
            };
            // the check says yes to the distance and no to another one
            yes("distance", "ellipsoid.checkQuadForm", dist(d));
            no("a wrong distance", "ellipsoid.checkQuadForm", dist(d + 1e-4));
        }
    }
}

void aux_hyperplane(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        const Ellipsoid E = aux_proper(rnd, n);
        const Tensor a = rnd.point(n);
        for (const double beta : {0.0, 20.0, -20.0}) {
            const Polytope P(Tensor::zeros({0, n}), Tensor::zeros({0}), a.expand_dims(0),
                             Tensor::from_data({beta}, {1}));
            const double d = E.distance(P);
            const std::vector<double> as = a.data();
            // the two norms of the formula, enclosed for the check
            const double A = dot(as, as);
            const double S = a.expand_dims(0).matmul(E.Q()).matmul(a.expand_dims(-1)).data()[0];
            const auto ask = [&](double value) {
                return aux_shape(E)
                    .set("q", vec(E.q()))
                    .set("a", vec(a))
                    .set("beta", num(beta))
                    .set("d", num(value))
                    .set("al", num(std::sqrt(A) * (1 - 1e-12)))
                    .set("au", num(std::sqrt(A) * (1 + 1e-12)))
                    .set("sl", num(std::sqrt(S) * (1 - 1e-12)))
                    .set("su", num(std::sqrt(S) * (1 + 1e-12)));
            };
            yes("distance to a hyperplane", "ellipsoid.checkHyperplaneDist", ask(d));
            no("a wrong distance", "ellipsoid.checkHyperplaneDist", ask(d + 1e-4));
        }
    }
}


// Generators, volume and rank ---------------------------------------------------------------------

/// Proper shapes and degenerate ones.
std::vector<Ellipsoid> aux_shapes(oracle::Random &rnd) {
    std::vector<Ellipsoid> all;
    for (const int64_t n : {1, 2, 3, 4}) {
        all.push_back(aux_proper(rnd, n));
    }
    for (const int64_t n : {2, 3, 4}) {
        const Tensor A = rnd.matrix(n, n - 1);
        all.emplace_back(rnd.point(n), A.matmul(A.matrix_transpose()));
    }
    all.emplace_back(rnd.point(2), Tensor::zeros({2, 2}));
    return all;
}

void aux_generators(oracle::Random &rnd) {
    for (const Ellipsoid &E : aux_shapes(rnd)) {
        const Tensor G = E.generators();
        yes("generators", "ellipsoid.checkGram", aux_shape(E).set("G", rows(G)));
        no("generators too long", "ellipsoid.checkGram",
           aux_shape(E).set("G", rows(G * 1.001 + 1e-3)));
    }
}

void aux_volume(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3, 4, 5}) {
        const Ellipsoid E = aux_proper(rnd, n);
        // also through the base class
        const ContSet &base = E;
        const double v = base.volume().data()[0];
        const auto ask = [&](double value) { return aux_shape(E).set("v", num(value)); };
        yes("volume", "ellipsoid.checkVolume", ask(v));
        no("a volume too large", "ellipsoid.checkVolume", ask(v * 1.0001));
        no("a volume too small", "ellipsoid.checkVolume", ask(v * 0.9999));
    }
}

void aux_rank(oracle::Random &rnd) {
    for (const Ellipsoid &E : aux_shapes(rnd)) {
        const int64_t n = E.dim();
        const int64_t r = static_cast<int64_t>(priv_rank(E.Q(), E.tol()).item());
        const double t = E.tol() * E.Q().eigh().first.max().item();
        const auto [V, W] = aux_split(E.Q(), t);
        test::check(int64_t(V.items.size()) == r, "the rank is the number of eigenvalues above");
        const Json request_of = Json::object()
                                    .set("n", Json(n))
                                    .set("Q", rows(E.Q()))
                                    .set("t", num(t))
                                    .set("V", V)
                                    .set("W", W);
        yes("rank", "ellipsoid.checkRank", request_of);
        // one direction on the wrong side
        std::vector<std::vector<double>> all;
        for (const Json *side : {&V, &W}) {
            for (const Json &row : side->items) {
                all.push_back(lean::read_scalars(row));
            }
        }
        const auto wrong = std::size_t(r == 0 ? 1 : r - 1);
        // one eigenvalue moved to the other side
        no("a rank off by one", "ellipsoid.checkRank",
           Json::object()
               .set("n", Json(n))
               .set("Q", rows(E.Q()))
               .set("t", num(t))
               .set("V", lean::wire_rows({all.begin(), all.begin() + std::ptrdiff_t(wrong)}))
               .set("W", lean::wire_rows({all.begin() + std::ptrdiff_t(wrong), all.end()})));
    }
}


// The strip ---------------------------------------------------------------------------------------

/// The factors a, b of the certificate: Q2^-1 = a Q^-1 + b C' M C in the least squares sense.
std::pair<double, double> aux_factors(const Tensor &P, const Tensor &S, const Tensor &P2) {
    const std::vector<double> p = P.data(), s = S.data(), t = P2.data();
    const std::vector<double> x =
        solve({{dot(p, p), dot(p, s)}, {dot(p, s), dot(s, s)}}, {dot(p, t), dot(s, t)});
    return {x[0], x[1]};
}

/// The factors that prove the intersection empty: the least value of (1 - l) (E - 1) + l (S - 1) is
/// positive for some l, and both are scaled by it.
std::optional<std::pair<double, double>> aux_apart(const Ellipsoid &E, const Tensor &C,
                                                   const Tensor &y, const Tensor &M) {
    const int64_t n = E.dim();
    const Tensor P = E.Q().inv(), q = E.q().expand_dims(-1), yc = y.expand_dims(-1);
    const Tensor S = C.matrix_transpose().matmul(M).matmul(C);
    // the minimiser of the combination for each l
    for (double l = 0.01; l < 1.0; l += 0.01) {
        const Tensor H = P * (1 - l) + S * l;
        const Tensor g = P.matmul(q) * (1 - l) + C.matrix_transpose().matmul(M).matmul(yc) * l;
        // its value there; positive means the two have no common point
        const Tensor x = H.inv().matmul(g);
        const Tensor from_q = x - q, from_y = yc - C.matmul(x);
        const double value =
            (1 - l) * (from_q.matrix_transpose().matmul(P).matmul(from_q).item() - 1) +
            l * (from_y.matrix_transpose().matmul(M).matmul(from_y).item() - 1);
        if (value > 1e-3) {
            test::check(x.size(0) == n, "the minimum has the dimension");
            return std::make_pair((1 - l) / value * 1.001, l / value * 1.001);
        }
    }
    return std::nullopt;
}

void aux_strip_case(const std::string &what, const Ellipsoid &E, const Tensor &C, const Tensor &y,
                    const Ellipsoid::StripResult &result, const Json &weight, const Tensor &M) {
    // the certificate of the strip: the input, the result and the two factors
    const Ellipsoid &E2 = result.first;
    Json ask = aux_shape(E).set("q", vec(E.q())).set("C", rows(C)).set("y", vec(y));
    for (const auto &[name, value] : weight.members) {
        ask.set(name, value);
    }
    double a = 1, b = 0;
    if (E2.representsa("emptySet")) {
        const auto factors = aux_apart(E, C, y, M);
        test::check(factors.has_value(), what + ": an empty result, but no certificate");
        if (factors) {
            std::tie(a, b) = *factors;
            yes(what, "ellipsoid.checkStrip",
                Json(ask).set("R", Json()).set("a", num(a)).set("b", num(b)));
            no(what + ", not proved", "ellipsoid.checkStrip",
               Json(ask).set("R", Json()).set("a", num(a * 0.5)).set("b", num(b * 0.5)));
        }
        return;
    }
    // the two sets meet: fit the factors to the shape of the result
    std::tie(a, b) =
        aux_factors(E.Q().inv(), C.matrix_transpose().matmul(M).matmul(C), E2.Q().inv());
    // a little more than the fit, so that rounding leaves the quadratic part positive
    a = std::max(a, 0.0) * (1 + 1e-10);
    b = std::max(b, 0.0) * (1 + 1e-10);
    // the request with a result, the right one or a wrong one
    const auto with = [&](const Tensor &Q2, const Tensor &q2) {
        return Json(ask)
            .set("R", Json::object().set("Q", rows(Q2)).set("q", vec(q2)))
            .set("a", num(a))
            .set("b", num(b));
    };
    yes(what, "ellipsoid.checkStrip", with(E2.Q(), E2.q()));
    no(what + ", a shape too small", "ellipsoid.checkStrip", with(E2.Q() * 0.999, E2.q()));
    no(what + ", a moved center", "ellipsoid.checkStrip", with(E2.Q(), E2.q() + 0.1));
}

void aux_strip(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        for (const int64_t m : {int64_t{1}, int64_t{2}}) {
            const Ellipsoid E = aux_proper(rnd, n);
            const Tensor C = rnd.matrix(m, n);
            for (const double shift : {0.3, 1.2, 25.0}) {
                const Tensor y = C.matmul(E.q().expand_dims(-1)).squeeze(-1) + shift;
                const double phi = 0.7;
                const Tensor M = Tensor::eye(m) * (1.0 / (phi * phi));
                aux_strip_case("intersect_strip", E, C, y, E.intersect_strip(C, phi, y),
                               Json::object().set("phi", num(phi)), M);
                // Liu: a noise ellipsoid instead of a width
                const Tensor B = Tensor::eye(m) + rnd.matrix(m, m) * 0.2;
                const Tensor V = B.matmul(B.matrix_transpose()) * 0.5;
                const Ellipsoid::StripMeasurement sys{V, Tensor::eye(m)};
                aux_strip_case("intersect_strip with a model", E, C, y,
                               E.intersect_strip(C, sys, y), Json::object().set("V", rows(V)),
                               V.inv());
            }
        }
    }
}


// The level set and the polygon -------------------------------------------------------------------

/// The matrix [[c, -h'], [-h, P]] of the quadratic function of the level set, read off its values.
Tensor aux_function(const LevelSet &L, int64_t n) {
    const auto f = [&](int64_t i, double a, int64_t j, double b) {
        std::vector<double> x(std::size_t(n), 0.0);
        if (i >= 0) {
            x[std::size_t(i)] += a;
        }
        if (j >= 0) {
            x[std::size_t(j)] += b;
        }
        return L.fun_han(Tensor::from_data(x, {n})).data()[0];
    };
    // constant, linear and quadratic part
    const int64_t k = n + 1;
    std::vector<double> F(std::size_t(k * k), 0.0);
    const auto at = [&](int64_t i, int64_t j) -> double & { return F[std::size_t(i * k + j)]; };
    // the coefficients from the values at the unit vectors
    at(0, 0) = f(-1, 0, -1, 0);
    for (int64_t i = 0; i < n; ++i) {
        const double plus = f(i, 1, -1, 0), minus = f(i, -1, -1, 0);
        at(i + 1, i + 1) = (plus + minus) / 2 - at(0, 0);
        at(0, i + 1) = at(i + 1, 0) = (plus - minus) / 4;
    }
    for (int64_t i = 0; i < n; ++i) {
        // the mixed terms
        for (int64_t j = 0; j < i; ++j) {
            const double v = f(i, 1, j, 1) - at(0, 0) - 2 * at(0, i + 1) - 2 * at(0, j + 1) -
                             at(i + 1, i + 1) - at(j + 1, j + 1);
            at(i + 1, j + 1) = at(j + 1, i + 1) = v / 2;
        }
    }
    return Tensor::from_data(F, {k, k});
}

void aux_level_set(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        const Ellipsoid E = aux_proper(rnd, n);
        // the level set of the ellipsoid as a quadratic function
        const LevelSet L = E.level_set();
        const Tensor F = aux_function(L, n);
        const auto ask = [&](const Tensor &G) {
            return aux_shape(E).set("q", vec(E.q())).set("F", rows(G));
        };
        yes("level_set", "ellipsoid.checkLevelSet", ask(F));
        no("another level", "ellipsoid.checkLevelSet", ask(F * 1.001));
        test::check(L.contains(E.q().expand_dims(0)).all() &&
                        !L.contains((E.q() + 100.0).expand_dims(0)).all(),
                    "the level set is that below zero");
    }
}

void aux_polygon(oracle::Random &rnd) {
    for (int k = 0; k < 3; ++k) {
        const Ellipsoid E = aux_proper(rnd, 2);
        const int64_t N = 7 + 5 * k;
        const Tensor V = E.polygon(N).vertices();
        test::check(V.size(0) >= N, "a polygon of N boundary points");
        const auto ask = [&](const Tensor &points) {
            return aux_shape(E).set("q", vec(E.q())).set("V", rows(points));
        };
        yes("polygon", "ellipsoid.checkPolygon", ask(V));
        no("points outside", "ellipsoid.checkPolygon", ask(E.q() + (V - E.q()) * 1.001));
        no("points inside", "ellipsoid.checkPolygon", ask(E.q() + (V - E.q()) * 0.999));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("ellipsoid.checkRadius")) {
        return test::finish("lean checks ellipsoid");
    }
    oracle::run("ellipsoid.checkRadius", aux_radius);
    oracle::run("ellipsoid.checkQuadForm", aux_norms);
    oracle::run("ellipsoid.checkHyperplaneDist", aux_hyperplane);
    oracle::run("ellipsoid.checkGram", aux_generators);
    oracle::run("ellipsoid.checkVolume", aux_volume);
    oracle::run("ellipsoid.checkRank", aux_rank);
    oracle::run("ellipsoid.checkStrip", aux_strip);
    oracle::run("ellipsoid.checkLevelSet", aux_level_set);
    oracle::run("ellipsoid.checkPolygon", aux_polygon);
    return test::finish("lean checks ellipsoid");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

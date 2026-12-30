// test_lean_checks_sets - the answers of ProbZonotope and Polytope that CORALean checks
//
// ProbZonotope generators, zonotope, interval, sup_norm and max_density, and the distance of points
// to a polytope (distance, hausdorff_distance): CORA.cpp answers through a decomposition or a
// quadratic program, and the oracle's check of the answer, exact over the rationals, says yes on
// it and no on a wrong one.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@probZonotope/generators.m [checked]
// ORACLE: contSet/@probZonotope/zonotope.m [checked]
// ORACLE: contSet/@probZonotope/interval.m [checked]
// ORACLE: contSet/@probZonotope/sup.m [checked]
// ORACLE: contSet/@probZonotope/max.m [checked]
// ORACLE: contSet/@polytope/distance.m [one-sided]
// ORACLE: contSet/@polytope/hausdorffDist.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A probabilistic zonotope of dimension n with q probabilistic generators.
ProbZonotope aux_prob(oracle::Random &rnd, int64_t n, int64_t q) {
    return {rnd.zonotope(n, 2), rnd.matrix(q, n), 2.0};
}

/// The request with the covariance of P and the factor m.
Json aux_covariance(const ProbZonotope &P, double m) {
    return request(P.dim()).set("S", rows(P.sigma())).set("m", num(m));
}

void aux_conversions(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        for (const int64_t q : {int64_t{1}, n + 1}) {
            const ProbZonotope P = aux_prob(rnd, n, q);
            const Tensor G = P.generators();
            // the generators of the distribution, and too long ones
            yes("generators", "probZonotope.checkGenerators",
                aux_covariance(P, 1).set("F", rows(G)));
            no("generators too long", "probZonotope.checkGenerators",
               aux_covariance(P, 1).set("F", rows(G * 1.001)));
            for (const double m : {0.0, 1.0, 3.0}) {
                const double peak = P.max_density(m);
                const auto density = [&](double value) {
                    return aux_covariance(P, m).set("v", num(value));
                };
                if (q >= n) {
                    yes("max_density", "probZonotope.checkMax", density(peak));
                    no("a density too large", "probZonotope.checkMax", density(peak * 1.0001));
                    no("a density too small", "probZonotope.checkMax", density(peak * 0.9999));
                }
                // the zonotope of the m-sigma set
                const Zonotope Z = P.zonotope(m);
                const auto zono = [&](const Tensor &c, const Tensor &generators) {
                    return aux_covariance(P, m)
                        .set("cm", vec(P.center()))
                        .set("Gm", rows(P.mean().generators()))
                        .set("c", vec(c))
                        .set("G", rows(generators));
                };
                yes("zonotope", "probZonotope.checkZonotope", zono(Z.center(), Z.generators()));
                no("another center", "probZonotope.checkZonotope",
                   zono(Z.center() + 1e-4, Z.generators()));
                no("another m", "probZonotope.checkZonotope",
                   zono(Z.center(), P.zonotope(m * 1.01 + 0.01).generators()));
                const Interval I = P.interval(m);
                const double s = P.sup_norm(m);
                // its box and the largest entry of the box
                const auto box = [&](const Tensor &lo, const Tensor &hi, double value) {
                    return aux_covariance(P, m)
                        .set("cm", vec(P.center()))
                        .set("Gm", rows(P.mean().generators()))
                        .set("F", rows(G * m))
                        .set("inf", vec(lo))
                        .set("sup", vec(hi))
                        .set("s", num(value));
                };
                yes("interval", "probZonotope.checkInterval", box(I.inf(), I.sup(), s));
                no("a narrow box", "probZonotope.checkInterval", box(I.inf() + 1e-4, I.sup(), s));
                no("another sup", "probZonotope.checkInterval", box(I.inf(), I.sup(), s * 1.001));
            }
        }
    }
}


// The distance to a polytope ----------------------------------------------------------------------

/// A nearest point of {x | A x <= b} to p and the multipliers, over the active sets.
std::pair<std::vector<double>, std::vector<double>>
aux_nearest(const std::vector<std::vector<double>> &A, const std::vector<double> &b,
            const std::vector<double> &p) {
    const std::size_t m = b.size(), n = p.size();
    std::vector<double> best = p, mu(m, 0.0);
    double distance = INFINITY;
    for (std::size_t mask = 0; mask < (std::size_t{1} << m); ++mask) {
        std::vector<std::size_t> active;
        for (std::size_t i = 0; i < m; ++i) {
            if ((mask >> i) & 1) {
                active.push_back(i);
            }
        }
        if (active.size() > n) {
            continue;
        }
        // the projection of p onto the active halfspaces
        std::vector<std::vector<double>> H;
        std::vector<double> h;
        // their Gram system
        for (const std::size_t i : active) {
            std::vector<double> row;
            row.reserve(active.size());
            for (const std::size_t j : active) {
                row.push_back(dot(A[i], A[j]));
            }
            H.push_back(row);
            h.push_back(dot(A[i], p) - b[i]);
        }
        const std::vector<double> y = solve(H, h);
        // the projection and its multipliers
        std::vector<double> x = p;
        for (std::size_t k = 0; k < active.size(); ++k) {
            for (std::size_t d = 0; d < n; ++d) {
                x[d] -= y[k] * A[active[k]][d];
            }
        }
        bool fine = std::all_of(y.begin(), y.end(), [](double v) { return v >= -1e-9; });
        for (std::size_t i = 0; i < m && fine; ++i) {
            fine = dot(A[i], x) <= b[i] + 1e-9;
        }
        double square = 0;
        for (std::size_t d = 0; d < n; ++d) {
            square += (x[d] - p[d]) * (x[d] - p[d]);
        }
        if (fine && square < distance) {
            distance = square;
            best = x;
            mu.assign(m, 0.0);
            for (std::size_t k = 0; k < active.size(); ++k) {
                mu[active[k]] = std::max(0.0, y[k]);
            }
        }
    }
    return {best, mu};
}

void aux_distance(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        // a box around the origin cut by random halfspaces
        std::vector<std::vector<double>> A;
        std::vector<double> b;
        for (int64_t i = 0; i < n; ++i) {
            for (const double sign : {1.0, -1.0}) {
                std::vector<double> row(std::size_t(n), 0.0);
                row[std::size_t(i)] = sign;
                A.push_back(row);
                b.push_back(1.0);
            }
        }
        for (int k = 0; k < 2; ++k) {
            A.push_back(rnd.point(n).data());
            b.push_back(0.5);
        }
        std::vector<double> flat;
        for (const auto &row : A) {
            flat.insert(flat.end(), row.begin(), row.end());
        }
        // the box cut by the two halfspaces
        const int64_t m = int64_t(b.size());
        const Polytope P(Tensor::from_data(flat, {m, n}), Tensor::from_data(b, {m}));
        // points away from the set, and two inside it
        const Tensor points = Tensor::concat({rnd.matrix(6, n) * 3.0, rnd.matrix(2, n) * 0.02}, 0);
        const std::vector<double> d = P.distance(points).data();
        const auto ask = [&](const std::vector<double> &p, double value) {
            const auto [x, mu] = aux_nearest(A, b, p);
            return request(n)
                .set("A", lean::wire_rows(A))
                .set("b", vec(b))
                .set("p", vec(p))
                .set("d", num(value))
                .set("x", vec(x))
                .set("mu", vec(mu));
        };
        // every point, and the farthest one for the Hausdorff distance
        double farthest = 0;
        std::size_t at = 0;
        for (std::size_t i = 0; i < d.size(); ++i) {
            const std::vector<double> p = points.slice(0, int64_t(i), int64_t(i) + 1).data();
            yes("distance", "polytope.checkDistance", ask(p, d[i]));
            no("a distance too large", "polytope.checkDistance", ask(p, d[i] + 1e-3));
            if (d[i] > 1e-2) {
                no("a distance too small", "polytope.checkDistance", ask(p, d[i] - 1e-3));
            }
            if (d[i] > farthest) {
                farthest = d[i];
                at = i;
            }
        }
        // the Hausdorff distance of the points: that of the farthest one, the others no farther
        const double h = P.hausdorff_distance(points);
        const std::vector<double> p = points.slice(0, int64_t(at), int64_t(at) + 1).data();
        yes("hausdorff_distance", "polytope.checkDistance", ask(p, h));
        test::check(std::all_of(d.begin(), d.end(), [&](double v) { return v <= h + kTol; }),
                    "no point is farther than the Hausdorff distance");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("polytope.checkDistance")) {
        return test::finish("lean checks sets");
    }
    oracle::run("probZonotope.checkGenerators", aux_conversions);
    oracle::run("polytope.checkDistance", aux_distance);
    return test::finish("lean checks sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

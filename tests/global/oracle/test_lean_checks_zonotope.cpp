// test_lean_checks_zonotope - the answers of Zonotope that CORALean checks
//
// volume, rank, orth_vectors, boundary_point and capsule: CORA.cpp answers through determinants, a
// decomposition or a linear program, and the oracle's check of the answer, exact over the
// rationals, says yes on it and no on a wrong one.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zonotope/volume_.m [checked]
// ORACLE: contSet/@zonotope/rank.m [checked]
// ORACLE: contSet/@zonotope/orthVectors.m [checked]
// ORACLE: contSet/@zonotope/boundaryPoint.m [checked]
// ORACLE: contSet/@zonotope/capsule.m [checked]
// ORACLE: matrixSet/@matZonotope/volume.m [checked]
// ORACLE: contSet/@contSet/volume.m [one-sided]
// ORACLE: contSet/@contSet/volume_.m [one-sided]
// ORACLE: contSet/@contSet/boundaryPoint.m [one-sided]
// ORACLE: contSet/@contSet/capsule.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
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

/// The request with the generators of Z.
Json aux_generated(const Zonotope &Z) { return request(Z.dim()).set("G", rows(Z.generators())); }

/// Zonotopes, those of too low rank included.
std::vector<Zonotope> aux_zonotopes(oracle::Random &rnd) {
    std::vector<Zonotope> all;
    for (const int64_t n : {1, 2, 3}) {
        for (const int64_t m : {n, n + 2}) {
            all.push_back(rnd.zonotope(n, m));
        }
    }
    for (const int64_t n : {2, 3}) {
        // generators in a subspace
        const Tensor G = rnd.matrix(n + 1, n - 1).matmul(rnd.matrix(n - 1, n));
        all.emplace_back(rnd.point(n), G);
    }
    return all;
}

void aux_volume(oracle::Random &rnd) {
    for (const Zonotope &Z : aux_zonotopes(rnd)) {
        // also through the base class
        const ContSet &base = Z;
        const double v = base.volume().data()[0];
        const auto ask = [&](double value) { return aux_generated(Z).set("v", num(value)); };
        // the volume, and wrong ones
        yes("volume", "zonotope.checkVolume", ask(v));
        no("a wrong volume", "zonotope.checkVolume", ask(v * 1.0001 + 1e-4));
    }
    // a matrix zonotope has the volume of its stacked matrices
    for (const int64_t h : {3, 4, 6}) {
        const Zonotope M = rnd.mat_zonotope(2, 2, h);
        const double v = M.volume().data()[0];
        const auto ask = [&](double value) {
            return aux_generated(M.stacked()).set("v", num(value));
        };
        yes("volume of a matrix zonotope", "zonotope.checkVolume", ask(v));
        no("a wrong volume of a matrix zonotope", "zonotope.checkVolume", ask(v * 1.0001 + 1e-4));
    }
}

void aux_rank(oracle::Random &rnd) {
    for (const Zonotope &Z : aux_zonotopes(rnd)) {
        const int64_t n = Z.dim();
        const double tol = 1e-6;
        const int64_t r = Z.rank(tol);
        const Tensor G = Z.generators();
        const auto [w, U] = G.matrix_transpose().matmul(G).eigh();
        // witnesses: the singular directions above and below the tolerance
        const std::vector<double> values = w.data();
        const Tensor R = U.matrix_transpose();
        std::vector<std::vector<double>> all;
        std::vector<std::size_t> above, below;
        for (int64_t i = 0; i < n; ++i) {
            (values[std::size_t(i)] > tol * tol + 1e-9 ? above : below).push_back(std::size_t(i));
        }
        for (const auto *side : {&above, &below}) {
            for (const std::size_t i : *side) {
                all.push_back(R.slice(0, int64_t(i), int64_t(i) + 1).data());
            }
        }
        // the two sides are the witnesses
        test::check(int64_t(above.size()) == r, "the rank is the number of singular values above");
        const auto ask = [&](int64_t k) {
            return Json::object()
                .set("n", Json(n))
                .set("G", rows(G))
                .set("tol", num(tol))
                .set("V", lean::wire_rows({all.begin(), all.begin() + std::ptrdiff_t(k)}))
                .set("W", lean::wire_rows({all.begin() + std::ptrdiff_t(k), all.end()}));
        };
        // the rank, and one that is off
        yes("rank", "zonotope.checkRank", ask(r));
        no("a rank off by one", "zonotope.checkRank", ask(r == 0 ? 1 : r - 1));
    }
}

void aux_orth_vectors(oracle::Random &rnd) {
    for (const int64_t n : {2, 3, 5}) {
        for (const int64_t m : {int64_t{1}, n - 1, n + 1}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const Tensor V = Z.orth_vectors();
            const auto ask = [&](const Tensor &vectors) {
                return aux_generated(Z).set("V", rows(vectors));
            };
            yes("orth_vectors", "zonotope.checkOrthVectors", ask(V));
            if (V.size(0) == 0) {
                no("a vector too many", "zonotope.checkOrthVectors", ask(Tensor::eye(n)));
                continue;
            }
            no("vectors too long", "zonotope.checkOrthVectors", ask(V * 1.001));
            no("vectors not orthogonal", "zonotope.checkOrthVectors", ask(V + 1e-4));
            no("a vector too few", "zonotope.checkOrthVectors", ask(V.slice(0, 1, V.size(0))));
        }
    }
}


// The boundary ------------------------------------------------------------------------------------

/// The witnesses of a boundary point x: the normal l of the facet through x, and factors.
std::pair<std::vector<double>, std::vector<double>> aux_witness(const Zonotope &Z,
                                                                const Tensor &x) {
    const int64_t n = Z.dim();
    const Polytope P = Z.polytope();
    const std::vector<double> A = P.A().data(), b = P.b().data(), xs = x.data(),
                              c = Z.center().data();
    std::size_t facet = 0;
    double best = -INFINITY;
    for (std::size_t i = 0; i < b.size(); ++i) {
        const std::vector<double> a(A.begin() + std::ptrdiff_t(i) * n,
                                    A.begin() + std::ptrdiff_t(i + 1) * n);
        const double slack = (dot(a, xs) - b[i]) / std::sqrt(dot(a, a));
        if (slack > best) {
            best = slack;
            facet = i;
        }
    }
    // its normal is the witness of the boundary
    const std::vector<double> l(A.begin() + std::ptrdiff_t(facet) * n,
                                A.begin() + std::ptrdiff_t(facet + 1) * n);
    // the generators off the facet at their ends, the others by least squares
    const Tensor &G = Z.generators();
    std::vector<double> beta(std::size_t(Z.nr_generators()), 0.0), rest = xs;
    // a generator along the facet is free, the others are at an end
    std::vector<std::size_t> free;
    for (std::size_t k = 0; k < beta.size(); ++k) {
        const std::vector<double> g = G.slice(0, int64_t(k), int64_t(k) + 1).data();
        const double along = dot(l, g);
        if (std::abs(along) <= 1e-9 * std::sqrt(dot(l, l) * dot(g, g))) {
            free.push_back(k);
        } else {
            beta[k] = along > 0 ? 1.0 : -1.0;
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        rest[std::size_t(i)] -= c[std::size_t(i)];
        for (std::size_t k = 0; k < beta.size(); ++k) {
            rest[std::size_t(i)] -= beta[k] * G.data()[k * std::size_t(n) + std::size_t(i)];
        }
    }
    // least squares for the free factors
    std::vector<std::vector<double>> g, H;
    std::vector<double> h;
    g.reserve(free.size());
    for (const std::size_t k : free) {
        g.push_back(G.slice(0, int64_t(k), int64_t(k) + 1).data());
    }
    // the normal equations
    for (const std::vector<double> &gi : g) {
        std::vector<double> row;
        row.reserve(g.size());
        for (const std::vector<double> &gj : g) {
            row.push_back(dot(gi, gj));
        }
        H.push_back(row);
        h.push_back(dot(gi, rest));
    }
    const std::vector<double> y = solve(H, h);
    for (std::size_t j = 0; j < free.size(); ++j) {
        beta[free[j]] = std::max(-1.0, std::min(1.0, y[j]));
    }
    return {beta, l};
}

void aux_boundary_point(oracle::Random &rnd) {
    for (const int64_t n : {2, 3}) {
        for (int k = 0; k < 4; ++k) {
            const Zonotope Z = rnd.zonotope(n, n + 2);
            const Tensor dir = rnd.point(n);
            // from the center, and from a point inside
            const Tensor start = k < 2 ? Z.center() : Z.center() + Z.generators().sum(0) * 0.3;
            const ContSet &base = Z;
            const Tensor x = k < 2 ? base.boundary_point(dir) : base.boundary_point(dir, start);
            // the point with the factors and the normal that prove it
            const auto ask = [&](const Tensor &point) {
                const auto [beta, l] = aux_witness(Z, point);
                return aux_generated(Z)
                    .set("c", vec(Z.center()))
                    .set("x", vec(point))
                    .set("dir", vec(dir))
                    .set("beta", vec(beta))
                    .set("l", vec(l));
            };
            // yes to the point, no to one nearer or farther
            yes("boundary_point", "zonotope.checkBoundaryPoint", ask(x));
            no("a point inside", "zonotope.checkBoundaryPoint", ask(start + (x - start) * 0.999));
            no("a point outside", "zonotope.checkBoundaryPoint", ask(start + (x - start) * 1.001));
        }
    }
}

void aux_capsule(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        for (const int64_t m : {int64_t{1}, n + 3}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const Capsule C = Capsule(Z);
            const auto ask = [&](const Tensor &c, const Tensor &g, double r) {
                return aux_generated(Z)
                    .set("c", vec(Z.center()))
                    .set("cc", vec(c))
                    .set("g", vec(g))
                    .set("r", num(r));
            };
            const double r = C.r().data()[0];
            yes("capsule", "zonotope.checkCapsule", ask(C.c(), C.generator(), r));
            no("a moved capsule", "zonotope.checkCapsule", ask(C.c() + 10.0, C.generator(), r));
            no("a short capsule", "zonotope.checkCapsule",
               ask(C.c(), C.generator() * 0.2, r * 0.2));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("zonotope.checkVolume")) {
        return test::finish("lean checks zonotope");
    }
    oracle::run("zonotope.checkVolume", aux_volume);
    oracle::run("zonotope.checkRank", aux_rank);
    oracle::run("zonotope.checkOrthVectors", aux_orth_vectors);
    oracle::run("zonotope.checkBoundaryPoint", aux_boundary_point);
    oracle::run("zonotope.checkCapsule", aux_capsule);
    return test::finish("lean checks zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

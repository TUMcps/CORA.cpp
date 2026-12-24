// test_lean_zonotope_set_operations - abs, box, cart_prod, compact and more against CORALean
//
// abs, box, cart_prod, compact, constraints_satisfied, enclose, convex_hull, contains of
// points and dominant_directions of Zonotope against the CORALean oracle.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonotope/abs.m
// ORACLE: contSet/@zonotope/box.m
// ORACLE: contSet/@zonotope/cartProd_.m
// ORACLE: contSet/@zonotope/compact_.m
// ORACLE: contSet/@zonotope/constrSat.m
// ORACLE: contSet/@zonotope/contains_.m
// ORACLE: contSet/@zonotope/convHull_.m
// ORACLE: contSet/@zonotope/dominantDirections.m
// ORACLE: contSet/@zonotope/enclose.m
// ORACLE: contSet/@contSet/cartProd.m
// ORACLE: contSet/@contSet/cartProd_.m
// ORACLE: contSet/@contSet/compact.m
// ORACLE: contSet/@contSet/compact_.m
// ORACLE: contSet/@contSet/convHull.m
// ORACLE: contSet/@contSet/convHull_.m
// ORACLE: contSet/@contSet/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/zonotope.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The columns of an (n, k) matrix as a sorted list, so that two matrices with the same columns in
/// another order compare equal.
std::vector<std::vector<double>> aux_sorted_columns(const std::vector<double> &data, int64_t n,
                                                    int64_t k) {
    std::vector<std::vector<double>> columns(k, std::vector<double>(n));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            columns[j][i] = data[i * k + j];
        }
    }
    std::sort(columns.begin(), columns.end());
    return columns;
}

/// enclose and convex_hull: CORA lists the generators (G+G2)/2, (c-c2)/2, (G-G2)/2, CORALean's
/// linComb (G+G2)/2, (G-G2)/2, (c-c2)/2: the same center and the same generators, in another order.
void aux_check_same_generators(const Zonotope &mine, const lean::Zonotope &theirs) {
    const Zonotope other = theirs.gather().first;
    const int64_t n = mine.dim(), m = mine.nr_generators();
    test::check(other.nr_generators() == m, oracle::op_name() + ": generator count");
    test::check(oracle::agree(oracle::op_name() + ".c", mine.center().expand_dims(-1),
                              other.center().expand_dims(-1)),
                oracle::op_name() + ": the same center");
    test::check(aux_sorted_columns(mine.generators().matrix_transpose().data(), n, m) ==
                    aux_sorted_columns(other.generators().matrix_transpose().data(), n, m),
                oracle::op_name() + ": the same generators, in another order");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const std::vector<std::pair<int, int>> sizes{{2, 3}, {5, 30}, {20, 200}};
    oracle::run("zonotope.abs", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            oracle::check(Z.abs(), lean::Zonotope(Z).abs());
        }
    });
    oracle::run("zonotope.box", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            oracle::check(Z.box().interval(), lean::Zonotope(Z).interval());
        }
    });
    oracle::run("zonotope.cartProd", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n + 1, m + 2);
            // Cartesian products
            oracle::check(Z.cart_prod(Z2), lean::Zonotope(Z).cart_prod(lean::Zonotope(Z2)));
        }
    });
    oracle::run("zonotope.compact", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            const Tensor &G = Z.generators().matrix_transpose();
            // a generator of zeros in the middle and at the end
            const Tensor zero = G.slice(-1, 0, 1).zeros_like();
            const Zonotope Zz = Zonotope(
                Z.center(), (Tensor::concat({G.slice(-1, 0, 2), zero, G.slice(-1, 2, m), zero}, -1))
                                .matrix_transpose());
            oracle::check(Zz.compact("zeros", 0.0), lean::Zonotope(Zz).compact("zeros", 0.0));
        }
        // generators with a zero entry and a short one stay, at tolerance 0 and at the default
        const Zonotope sparse(Tensor({0.0, 0.0}),
                              Tensor({{1.0, 0.0}, {0.0, 0.0}, {0.0, 2.0}, {0.03, 0.04}}));
        oracle::check(sparse.compact("zeros", 0.0), lean::Zonotope(sparse).compact("zeros", 0.0));
        oracle::check(sparse.compact(), lean::Zonotope(sparse).compact("zeros", 0.0));
        // a batch keeps a generator that one member has, the other member a zero there
        const Zonotope full = rnd.zonotope(2, 2);
        const Tensor &G = full.generators();
        const Zonotope batch(
            Tensor::concat({full.center().expand_dims(0), full.center().expand_dims(0)}, 0),
            Tensor::concat(
                {G.expand_dims(0),
                 Tensor::concat({G.slice(0, 0, 1), G.slice(0, 1, 2) * 0.0}, 0).expand_dims(0)},
                0));
        const Zonotope kept = batch.compact("zeros", 0.0);
        oracle::check(Zonotope(kept.center().slice(0, 0, 1).squeeze(0),
                               kept.generators().slice(0, 0, 1).squeeze(0)),
                      lean::Zonotope(full).compact("zeros", 0.0));
    });
    oracle::run("zonotope.constrSat", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            // constraints just above and just below the support of Z
            const Tensor C = rnd.matrix(3, n);
            const Tensor sup = Z.linear_map(C).interval().sup();
            for (const double margin : {1e-3, -1e-3}) {
                // d (k); the oracle takes CORA's column
                const Tensor d = sup + margin;
                oracle::check(Z.constraints_satisfied(C, d),
                              lean::Zonotope(Z).constr_sat(C, d.expand_dims(-1)));
            }
        }
    });
    oracle::run("zonotope.enclose", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n, m);
            // enclose
            aux_check_same_generators(Z.enclose(Z2), lean::Zonotope(Z).enclose(lean::Zonotope(Z2)));
        }
    });
    oracle::run("zonotope.convHull", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n, m);
            aux_check_same_generators(Z.convex_hull(Z2),
                                      lean::Zonotope(Z).convex_hull(lean::Zonotope(Z2)));
        }
    });
    oracle::run("zonotope.contains", [](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {3, 5}}) {
            // a scaled copy about the center lies inside (0.1) or outside (3) a random zonotope
            const Zonotope Z = rnd.zonotope(n, m);
            const Zonotope inner(Z.center(), Z.generators() * 0.1),
                outer(Z.center(), Z.generators() * 3.0);
            for (const Zonotope *S : {&inner, &outer}) {
                oracle::check(cora::sets::detail::contains_impl(Z, *S, 0.0),
                              lean::Zonotope(Z).contains(lean::Zonotope(*S), 0.0));
            }
        }
    });
    oracle::run("zonotope.contains", [&](oracle::Random &rnd) {
        // points on rays from the center as point zonotopes: the oracle's test is sufficient
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 8}, {6, 40}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const std::vector<double> c = Z.center().data();
            for (const double factor : {0.3, 0.9, 0.999, 1.001, 1.5, 4.0}) {
                // the point on the ray through the boundary at that factor
                const std::vector<double> b = Z.boundary_point(rnd.direction(n)).data();
                std::vector<double> p(n);
                for (int64_t i = 0; i < n; ++i) {
                    p[i] = c[i] + factor * (b[i] - c[i]);
                }
                const Tensor point = Tensor::like(Z.center(), p, {n});
                const auto theirs = lean::Zonotope(Z).contains(
                    lean::Zonotope(Zonotope(point, point.zeros_like({1, n}))));
                const bool mine = Z.contains(point).all();
                // agreeing where the oracle can decide (well inside, outside)
                if (factor == 0.3 || factor > 1.0) {
                    oracle::check(mine, theirs);
                } else {
                    // near the boundary it proves nothing that is not inside
                    test::check(!theirs.value || mine,
                                "contains: a point the oracle proves is inside");
                    test::check(mine == (factor < 1.0), "contains: near the boundary, on its side");
                }
            }
        }
    });
    oracle::run("zonotope.dominantDirections", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {3, 9}, {4, 12}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const auto theirs = lean::Zonotope(Z).dominant_directions();
            test::check(theirs.has_value(), "dominantDirections: the oracle found directions");
            test::check(aux_sorted_columns(Z.dominant_directions().data(), n, n) ==
                            aux_sorted_columns(theirs->gather().data(), n, n),
                        "dominantDirections: the same generators");
        }
    });
    // products with a point and an interval: their zonotopes
    oracle::run("zonotope.cartProd", [](oracle::Random &rnd) {
        const Zonotope Z = rnd.zonotope(2, 4);
        const Tensor p = rnd.point(3);
        const Zonotope point(p, Tensor::zeros({0, 3}));
        const Interval I = rnd.box(3);
        oracle::check(Z.cart_prod(p), lean::Zonotope(Z).cart_prod(lean::Zonotope(point)));
        oracle::check(Zonotope::cart_prod(p, Z),
                      lean::Zonotope(point).cart_prod(lean::Zonotope(Z)));
        oracle::check(Z.cart_prod(I),
                      lean::Zonotope(Z).cart_prod(lean::Interval(I).zonotope()));
    });
    return test::finish("lean zonotope set operations");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_lean_polytope_contains_exact - points in a halfspace polytope, exact, against CORALean
//
// At the tolerance 0 Polytope::contains decides a point exactly (priv_contains_exact): the verdict
// equals that of CORALean's HPolytope.containsPoint for points inside, outside, on a facet, one
// double beyond it and on an equality that rounding would accept. The flags of a cloud, most of
// them from rounded offsets and their bounds (priv_contains_points), equal its answers one by one.

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       23-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: coracpp/polytope/contains_exact

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The verdict at the tolerance 0 against CORALean's; returns it.
bool aux_compare(const Polytope &P, const std::vector<double> &x) {
    const Tensor point = Tensor::from_data(x, {int64_t(x.size())});
    const bool mine = P.contains(point, "exact", 0.0).all();
    const bool theirs = lean::Polytope(P).contains_point(point.expand_dims(-1));
    test::check(mine == theirs, "polytope.containsPoint: " + std::to_string(mine) + " against " +
                                    std::to_string(theirs));
    return mine;
}

/// Random points, and points on a face of the box [-2, 2]^n, and one double beyond it.
void aux_random(Random &rnd, int64_t n) {
    const Tensor eye = Tensor::eye(n), negative = eye * 0.0 - eye;
    const Polytope P(Tensor::concat({eye, negative, rnd.matrix(2, n)}, 0),
                     Tensor::concat({Tensor::ones({2 * n}) * 2.0, Tensor::ones({2}) * 3.0}, 0));
    for (int k = 0; k < 8; ++k) {
        aux_compare(P, rnd.point(n).data());
    }
    std::vector<double> x(std::size_t(n), 0.0);
    aux_compare(P, x);
    x[0] = 2.0;
    aux_compare(P, x);
    x[0] = std::nextafter(2.0, 3.0);
    aux_compare(P, x);
}

/// Rows whose rounded sum is the offset while the exact one is not: 0.1 x + 0.2 y against 0.3.
void aux_rounding() {
    const Polytope inequality(Tensor({{0.1, 0.2}}), Tensor::from_data({0.3}, {1}));
    const Polytope equality(Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor({{0.1, 0.2}}),
                            Tensor::from_data({0.3}, {1}));
    for (const Polytope *P : {&inequality, &equality}) {
        test::check(!aux_compare(*P, {1.0, 1.0}), "0.1 + 0.2 is more than 0.3");
        aux_compare(*P, {3.0, 0.0});
        aux_compare(*P, {0.0, 1.5});
        aux_compare(*P, {0.5, 0.5});
    }
}

/// 100 points in one call: random ones, points on the facets |x_i| = 2 and one double beside them.
void aux_cloud(Random &rnd) {
    constexpr int64_t n = 3, count = 100;
    const Tensor eye = Tensor::eye(n);
    const Polytope P(Tensor::concat({eye, eye * -1.0, rnd.matrix(2, n)}, 0),
                     Tensor::concat({Tensor::ones({2 * n}) * 2.0, Tensor::ones({2}) * 3.0}, 0));
    std::vector<double> x = (rnd.matrix(count, n) * 0.5).data();
    const std::vector<double> facet{2.0, std::nextafter(2.0, 3.0), -2.0, std::nextafter(2.0, 1.0)};
    for (std::size_t k = 0; k < std::size_t(count); k += 3) {
        x[k * std::size_t(n) + k % std::size_t(n)] = facet[k % facet.size()];
    }
    // the oracle answers point by point
    const Tensor X = Tensor::from_data(x, {count, n});
    const lean::Polytope oracle(P);
    std::vector<double> theirs;
    for (int64_t k = 0; k < count; ++k) {
        const Tensor point = X.slice(0, k, k + 1).matrix_transpose();
        theirs.push_back(oracle.contains_point(point) ? 1.0 : 0.0);
    }
    // one call for the cloud, and the points that its offsets decide
    test::check(P.contains(X, "exact", 0.0).tensor().data() == theirs, "a cloud, contains");
    test::check(priv_contains_points(P.constraints(), X).data() == theirs,
                "a cloud, priv_contains_points");
    const std::vector<double> states = priv_point_states(P.constraints(), X).data();
    const auto open = std::count(states.begin(), states.end(), 2.0);
    test::check(open > 0 && open < count / 2, "most points need no exact test");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("polytope.containsPoint", [](Random &rnd) {
        for (const int64_t n : {1, 2, 3, 5}) {
            aux_random(rnd, n);
        }
        aux_rounding();
        aux_cloud(rnd);
        // a sum that rounds to the offset and is larger
        const Polytope half(Tensor({{1.0, 1.0}}), Tensor::from_data({1.0}, {1}));
        test::check(!aux_compare(half, {1.0, 0x1p-60}), "1 + 2^-60 is more than 1");
    });
    // the one point of R^0 (no lean value): in unless the row 0 <= -1 excludes it
    test::oracle::run("polytope.containsPoint", [](Random &) {
        const Polytope none(Tensor::zeros({1, 0}), Tensor::from_data({-1.0}, {1}));
        const Polytope all(Tensor::zeros({1, 0}), Tensor::from_data({1.0}, {1}));
        test::check(!none.contains(Tensor::zeros({0})) && all.contains(Tensor::zeros({0})),
                    "contains: the point of R^0");
    });
    return test::finish("lean polytope contains exact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_lean_polytope_contains_exact - points in a halfspace polytope, exact, against CORALean
//
// At the tolerance 0 Polytope::contains decides a point exactly (priv_contains_exact): the verdict
// equals that of CORALean's HPolytope.containsPoint for points inside, outside, on a facet, one
// double beyond it and on an equality that rounding would accept.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/polytope/contains_exact

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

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
        // a sum that rounds to the offset and is larger
        const Polytope half(Tensor({{1.0, 1.0}}), Tensor::from_data({1.0}, {1}));
        test::check(!aux_compare(half, {1.0, 0x1p-60}), "1 + 2^-60 is more than 1");
    });
    return test::finish("lean polytope contains exact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

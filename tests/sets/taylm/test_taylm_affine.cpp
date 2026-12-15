// test_taylm_affine - Taylm affine: affine arithmetic as the models of order 1
//
// The models of order 1 of a random interval are its centers and radii, and sin of them encloses
// sin at random points (the error term is the remainder). The square of an affine form moves its
// quadratic term to the remainder.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@affine/affine.m
// PROPERTY: contSet/@affine/affine.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "taylm_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. random intervals: the order, the bounds, and sin of the forms
    Rng rng(18);
    for (int k = 0; k < 10; ++k) {
        const std::vector<double> u = rng.uniform(2, -2.0, 2.0), v = rng.uniform(2, -2.0, 2.0);
        const Interval I(vec({std::min(u[0], v[0]), std::min(u[1], v[1])}),
                         vec({std::max(u[0], v[0]), std::max(u[1], v[1])}));
        const std::vector<Taylm> x = Taylm::affine(I);
        check(x.size() == 2 && x[0].max_order() == 1, "affine: one form of order 1 per coordinate");
        check(close(x[1].bounds()[0], std::min(u[1], v[1])) &&
                  close(x[1].bounds()[1], std::max(u[1], v[1])),
              "affine: the bounds of the interval");
        check(test::encloses(
                  x[0].sin(), [](double y) { return std::sin(y); }, x[0], rng),
              "affine: sin");
    }

    // 2. x^2 on [-1, 1]: the square goes to the remainder [0, 1]
    const std::vector<Taylm> y = Taylm::affine(Interval(vec({-1.0}), vec({1.0})));
    const Taylm sq = y[0].times(y[0]);
    check(sq.get_coef().size() <= 1 && close(sq.remainder()[0], 0.0) &&
              close(sq.remainder()[1], 1.0),
          "affine: the quadratic term is the error term");

    // 3. an unbounded interval
    check(test::raises([] { Taylm::affine(Interval(vec({0.0}), vec({INFINITY}))); },
                       Error::wrong_value),
          "affine: unbounded");

    // 4. the checks off
    ChecksScope off(false);
    check(Taylm::affine(Interval(vec({0.0}), vec({1.0})))[0].max_order() == 1,
          "affine: valid with checks off");
    return test::finish("taylm affine");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

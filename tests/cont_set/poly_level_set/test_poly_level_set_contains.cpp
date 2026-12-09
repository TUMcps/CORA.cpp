// test_poly_level_set_contains - PolyLevelSet contains: unit box [-1, 1]^p and equation rows

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: unit test for PolyLevelSet::contains

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <limits>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // unit circle x_0^2 + x_1^2 = 1 intersected with [-1, 1]^2
        const PolyLevelSet circle(Tensor::from_data({1.0, 1.0}, {1, 2}),
                                  Tensor::from_data({1.0}, {1}), {{2, 0}, {0, 2}}, 2);
        check(circle.contains(Tensor::from_data({1.0, 0.0, 0.0, -1.0}, {2, 2})).all(),
              b + ": points on circle in unit box");
        check(
            test::close(
                circle.contains(Tensor::from_data({1.0, 0.0, 0.0, 0.0, 2.0, 0.0}, {3, 2})).tensor(),
                {1.0, 0.0, 0.0}),
            b + ": a flag per point");
        check(!circle.contains(Tensor::from_data({0.0, 0.0}, {1, 2})),
              b + ": point inside interval violating equation");
        // x_0 = 1: the point (1, -0.5) meets it, x_1 is free
        const PolyLevelSet line(Tensor::from_data({1.0, 0.0}, {1, 2}),
                                Tensor::from_data({1.0}, {1}), {{1, 0}, {0, 1}}, 2);
        check(line.contains(Tensor::from_data({1.0, -0.5}, {1, 2})),
              b + ": point meeting equation in interval");
        // the point 1.5 solves x_0 = 1.5 but is outside [-1, 1]
        const PolyLevelSet outside(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({1.5}, {1}),
                                   {{1}}, 1);
        check(!outside.contains(Tensor::from_data({1.5}, {1, 1})),
              b + ": point outside [-1, 1]^p is rejected");
        // tolerance relaxes both the unit box and the equation residual
        check(line.contains(Tensor::from_data({1.0005, 0.0}, {1, 2}), 1e-3),
              b + ": point within explicit tol");
        check(!line.contains(Tensor::from_data({1.0005, 0.0}, {1, 2}), 1e-5),
              b + ": point outside tighter tol");
        // empty system accepts all points in [-1, 1]^p and rejects outside [-1, 1]^p
        const PolyLevelSet empty = PolyLevelSet::none(line.b(), 2);
        // a flag per point of the empty system
        check(empty.contains(Tensor::from_data({-1.0, 1.0, 0.25, -0.5}, {2, 2})).all(),
              b + ": empty system accepts unit box");
        // the flags of a point inside and one outside
        check(test::close(empty.contains(Tensor::from_data({-1.0, 1.0, 1.2, 0.0}, {2, 2})).tensor(),
                          {1.0, 0.0}),
              b + ": empty system, a flag per point");
        // outside the interval, and no points
        check(!empty.contains(Tensor::from_data({1.2, 0.0}, {1, 2})),
              b + ": empty system rejects outside interval");
        check(empty.contains(Tensor::zeros({0, 2})).tensor().numel() == 0,
              b + ": no points, no flags");
    });

    const PolyLevelSet p(Tensor::from_data({1.0}, {1, 1}), Tensor::from_data({0.5}, {1}), {{1}}, 1);
    check(test::raises([&] { (void)p.contains(Tensor::from_data({0.5}, {1, 1}), -1e-3); },
                       Error::wrong_value),
          "contains: negative tolerance");
    check(test::raises(
              [&] {
                  (void)p.contains(Tensor::from_data({0.5}, {1, 1}),
                                   std::numeric_limits<double>::quiet_NaN());
              },
              Error::wrong_value),
          "contains: NaN tolerance");
    check(test::raises([&] { (void)p.contains(Tensor::zeros({1, 2})); }, Error::dimension_mismatch),
          "contains: wrong point dimension");
    // an empty system tests the interval only, but still refuses a point of another dimension
    const PolyLevelSet none = PolyLevelSet::none(p.b(), 1);
    check(test::raises([&] { (void)none.contains(Tensor::zeros({1, 2})); },
                       Error::dimension_mismatch),
          "contains: wrong point dimension, no rows");

    ChecksScope off(false);
    check(p.contains(Tensor::from_data({0.5}, {1, 1})), "contains: valid with checks off");
    return test::finish("poly_level_set contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

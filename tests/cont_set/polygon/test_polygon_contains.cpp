// test_polygon_contains - Polygon::contains: points in a vertex triangle of a piece

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/contains_.m
// PROPERTY: contSet/@polygon/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "polygon_testing.h"
#include "testing.h"

#include <cmath>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: random points of the L are inside iff they lie in [0,2]x[0,1] or [0,1]x[1,2].
void classified() {
    Rng rng(3);
    const Polygon L = test::l_shape();
    const Tensor X = test::random_points(rng, 200, -0.5, 2.5);
    int wrong = 0;
    for (int i = 0; i < 200; ++i) {
        const std::vector<double> x = test::row(X, i).data();
        const bool in =
            (x[0] >= 0 && x[1] >= 0) && ((x[0] <= 2 && x[1] <= 1) || (x[0] <= 1 && x[1] <= 2));
        wrong += L.contains(test::row(X, i)) != in;
    }
    check(wrong == 0, "contains: every random point is classified as the L");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    classified();
    check(test::l_shape().contains(Tensor({{0.5, 1.5}, {1.5, 0.5}})).all() &&
              !test::l_shape().contains(vec({1.5, 1.5})) &&
              test::unit_square().contains(vec({1.0, 1.0})),
          "contains: inside, outside, a corner");
    check(
        test::close(test::l_shape().contains(Tensor({{0.5, 1.5}, {1.5, 1.5}, {1.5, 0.5}})).tensor(),
                    {1.0, 0.0, 1.0}),
        "contains: a flag per point");
    check(test::raises([] { test::l_shape().contains(vec({1.0, 0.0, 0.0})); },
                       Error::dimension_mismatch),
          "contains: points of three entries are refused");
    check(
        test::raises([] { test::l_shape().contains(vec({1.0, 0.0}), 0.1); }, Error::not_supported),
        "contains: a tolerance is not supported");
    {
        ChecksScope off(false);
        check(test::l_shape().contains(vec({0.5, 0.5})), "contains: the same with the checks off");
    }
    return test::finish("polygon contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

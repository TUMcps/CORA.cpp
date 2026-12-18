// test_polygon_expand_boundaries - Polygon::expand_boundaries
//
// Hand case: the unit square expanded by 1 holds the points within 1 and has at most the area of
// the square expanded by pointed corners; the stated property on random polygons: every point
// within d of a sample of the polygon lies in the result.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/expandBoundaries.m
// PROPERTY: contSet/@polygon/expandBoundaries.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "polygon_testing.h"
#include "testing.h"

#include <cmath>
#include <numbers>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unit square expanded by 1: the disc of radius 1 about every point is inside.
void hand_case(const std::string &b) {
    const Polygon big = test::unit_square().expand_boundaries(1.0);
    check(big.contains(vec({1.9, 0.5})).all() && big.contains(vec({-0.7, -0.7})).all(),
          b + ": the points within 1 are inside");
    check(big.volume() >= 1.0 + 4.0 + 3.14159 &&
              big.volume() < 1.0 + 4.0 + 4.0 * 1.0 / std::cos(std::numbers::pi / 32),
          b + ": the area is that of the disc corners up to the circumscribed corners");
    check(close(test::unit_square().expand_boundaries(0.0).volume(), 1.0), b + ": d = 0");
}

/// The points within d of sampled points of a random polygon are in the result.
void property(const std::string &b) {
    Rng rng(6);
    for (int k = 0; k < 4; ++k) {
        const Polygon P = test::random_polygon(rng, 2);
        const Polygon big = P.expand_boundaries(0.25);
        const Tensor on = P.rand_point(30, rng);
        const Tensor shifted =
            on + Tensor::from_data({0.25 * std::cos(1.0), 0.25 * std::sin(1.0)}, {1, 2});
        check(big.contains(shifted).all(), b + ": the sample shifted by d is inside");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_case(b);
        property(b);
    });
    check(test::raises([] { test::unit_square().expand_boundaries(-1.0); }, Error::not_supported),
          "expand_boundaries: shrinking");
    {
        ChecksScope off(false);
        check(test::unit_square().expand_boundaries(1.0).volume() > 1.0,
              "expand_boundaries: the same with the checks off");
    }
    return test::finish("polygon expand_boundaries");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

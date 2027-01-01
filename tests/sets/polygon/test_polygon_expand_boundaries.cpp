// test_polygon_expand_boundaries - Polygon::expand_boundaries
//
// Hand case: the unit square expanded by 1 holds the points within 1 and has at most the area of
// the square expanded by pointed corners; the stated property on random polygons: every point
// within d of a sample of the polygon lies in the result.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   01-January-2027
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

/// PROPERTY: a point of the shrunk L moved by less than d stays in the L.
void shrinking_property(const std::string &b) {
    const Polygon L = test::l_shape(), small = L.expand_boundaries(-0.2);
    check(small.volume() > 0.5 && small.volume() < L.volume(), b + ": the L shrinks");
    Rng rng(8);
    const Tensor on = small.rand_point(40, rng);
    for (int k = 0; k < 8; ++k) {
        const double a = 0.8 * k;
        const Tensor by = Tensor::from_data({0.199 * std::cos(a), 0.199 * std::sin(a)}, {1, 2});
        check(L.contains(on + by).all(), b + ": a shrunk point moved by less than d");
    }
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
        shrinking_property(b);
    });
    // shrinking: the square [0, 1]^2 by 0.25 is [0.25, 0.75]^2, by 1 it is empty
    check(close(test::unit_square().expand_boundaries(-0.25).volume(), 0.25),
          "expand_boundaries: shrinking a square");
    check(test::unit_square().expand_boundaries(-1.0).volume() == 0.0,
          "expand_boundaries: shrunk to nothing");
    // a distance that is not finite
    check(test::raises([] { (void)test::unit_square().expand_boundaries(std::nan("")); },
                       Error::wrong_value),
          "expand_boundaries: a distance that is not finite");
    {
        ChecksScope off(false);
        check(test::unit_square().expand_boundaries(1.0).volume() > 1.0,
              "expand_boundaries: the same with the checks off");
    }
    return test::finish("polygon expand_boundaries");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

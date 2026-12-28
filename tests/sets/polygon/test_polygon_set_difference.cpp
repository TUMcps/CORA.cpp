// test_polygon_set_difference - Polygon::set_difference: every piece cut by the other's pieces

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/subtract.m
// PROPERTY: contSet/@polygon/subtract.m
// CORA: contSet/@polygon/mldivide.m
// PROPERTY: contSet/@polygon/mldivide.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "polygon_testing.h"
#include "testing.h"

#include <cmath>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The share of N random points of [-4, 4]^2 where the polygon R answers as `in` says.
template <class F>
bool aux_classifies(const Polygon &R, Rng &rng, F in) {
    const Tensor X = test::random_points(rng, 300, -4, 4);
    for (int i = 0; i < 300; ++i) {
        if (R.contains(test::row(X, i)) != in(test::row(X, i))) {
            return false;
        }
    }
    return true;
}

/// Stated properties: the parts are disjoint and lie in A, the areas add up (|A \ B| = |A| -
/// |A n B|), and random points are in it iff in A and not in B (off the boundaries).
void defining_properties() {
    Rng rng(23);
    for (int trial = 0; trial < 15; ++trial) {
        const Polygon A = test::random_polygon(rng, 2), B = test::random_polygon(rng, 2);
        const Polygon R = A.set_difference(B);
        double sum = 0;
        for (const Polytope &P : R.pieces()) {
            sum += P.volume();
        }
        check(close(sum, R.volume(), 1e-9), "set_difference: the parts do not overlap");
        check(close(R.volume(), A.volume() - A.intersect(B).volume(), 1e-9),
              "set_difference: |A \\ B| = |A| - |A n B|");
        check(aux_classifies(R, rng,
                             [&](const Tensor &x) { return A.contains(x) && !B.contains(x); }),
              "set_difference: random points are in it iff in A and not in B");
    }
}

/// The sum of the areas of the pieces.
double aux_sum(const Polygon &R) {
    double sum = 0;
    for (const Polytope &P : R.pieces()) {
        sum += P.volume();
    }
    return sum;
}

/// A road: quadrilaterals that share their ends, in a box. The difference has few pieces, the
/// area of the box without the road, and holds the points that the road does not.
void road_in_a_box() {
    Rng rng(41);
    for (int trial = 0; trial < 5; ++trial) {
        std::vector<Polytope> lane;
        double low = rng.uniform(-1.0, 0.0), x = -3.0;
        for (int i = 0; i < 24; ++i) {
            const double next = rng.uniform(-1.0, 0.0);
            lane.emplace_back(Tensor::from_data(
                {x, low, x + 0.25, next, x + 0.25, next + 1.0, x, low + 1.0}, {4, 2}));
            low = next;
            x += 0.25;
        }
        const Polygon box(Tensor({{-4.0, -4.0}, {4.0, -4.0}, {4.0, 4.0}, {-4.0, 4.0}}));
        const Polygon road(lane), R = box.set_difference(road);
        // 24 quadrilaterals of width 0.25 and height 1 along six units
        check(close(R.volume(), 64.0 - 6.0, 1e-9), "set_difference: the box without the road");
        check(close(aux_sum(R), R.volume(), 1e-9), "set_difference: the parts stay disjoint");
        check(R.pieces().size() <= 100, "set_difference: parts that fit are joined");
        check(aux_classifies(R, rng, [&](const Tensor &p) { return !road.contains(p); }),
              "set_difference: random points are in it iff not on the road");
    }
}

/// A part far from what is subtracted stays one piece.
void apart_stays_whole() {
    const Polygon square(Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}}));
    const Polygon far(Tensor({{5.0, 5.0}, {6.0, 5.0}, {5.0, 6.0}}));
    const Polygon R = square.set_difference(far);
    check(R.pieces().size() == 1 && close(R.volume(), 1.0), "set_difference: apart stays whole");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    defining_properties();
    road_in_a_box();
    apart_stays_whole();
    check(close(test::l_shape().set_difference(test::unit_square()).volume(), 2.0),
          "set_difference: the L without the square");
    // an invalid operand is refused before the operation
    check(test::raises([] { Polygon(Tensor::from_data({0.0, 0.0, 0.0}, {1, 3})); },
                       Error::wrong_input_in_constructor),
          "set_difference: an operand of three columns is refused");
    {
        ChecksScope off(false);
        check(close(test::l_shape().set_difference(test::unit_square()).volume(), 2.0),
              "set_difference: the same with the checks off");
    }
    return test::finish("polygon set_difference");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

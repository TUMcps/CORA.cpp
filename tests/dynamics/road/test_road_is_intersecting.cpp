// test_road_is_intersecting - rectangles and whether they meet
//
// Hand cases and random ones against points of both.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/intersection/Rectangle.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/intersection/Rectangle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Rectangles by hand, and random ones against points of a grid in both.
void aux_rectangles() {
    const Rectangle a{4.0, 2.0};
    check(a.is_intersecting({4.0, 2.0, 0.3, {1.0, 1.0}}), "overlap");
    check(a.is_intersecting({4.0, 2.0, 0.0, {4.0, 0.0}}), "touching");
    check(!a.is_intersecting({4.0, 2.0, 0.0, {4.001, 0.0}}), "apart");
    check(close(a.radius(), std::sqrt(5.0)), "radius");
    check(close(a.vertices(), {2, 1, 2, -1, -2, -1, -2, 1}, 1e-12), "corners");
    check(raises([] { Rectangle{-1.0, 1.0}.radius(); }, Error::wrong_value), "size");
    Rng rng(13);
    for (int run = 0; run < 200; ++run) {
        const Rectangle p{rng.uniform(0.5, 3.0),
                          rng.uniform(0.5, 3.0),
                          rng.uniform(-3.0, 3.0),
                          {rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0)}};
        const Rectangle q{
            rng.uniform(0.5, 3.0), rng.uniform(0.5, 3.0), rng.uniform(-3.0, 3.0), {0.0, 0.0}};
        // a point of p inside q proves an overlap
        for (int s = 0; s < 50; ++s) {
            const double x = rng.uniform(-0.5, 0.5) * p.width,
                         y = rng.uniform(-0.5, 0.5) * p.height;
            const double c = std::cos(p.orientation), n = std::sin(p.orientation);
            const double gx = c * x - n * y + p.position[0], gy = n * x + c * y + p.position[1];
            const double cq = std::cos(q.orientation), nq = std::sin(q.orientation);
            if (std::abs(cq * gx + nq * gy) <= q.width / 2 &&
                std::abs(-nq * gx + cq * gy) <= q.height / 2) {
                check(p.is_intersecting(q) && q.is_intersecting(p), "a common point");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_rectangles(); });
    // the same with the checks off
    ChecksScope off(false);
    check(Rectangle{1.0, 1.0}.is_intersecting({1.0, 1.0}), "the same with the checks off");
    return test::finish("road is_intersecting");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

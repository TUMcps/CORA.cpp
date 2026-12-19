// test_polygon_remove_collinear_points - Polygon::remove_collinear_points
//
// Hand case: a square with a vertex in the middle of every edge has four vertices left and the same
// area; the stated property on random polygons: the region (area, points) is unchanged.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polygon/removeCollinearPoints.m
// PROPERTY: contSet/@polygon/removeCollinearPoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/polygon/polygon.h"
#include "polygon_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square with the midpoints of its edges.
void hand_case(const std::string &b) {
    const Polygon eight =
        test::boundary({{0, 0}, {1, 0}, {2, 0}, {2, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}});
    const Polygon four = eight.remove_collinear_points();
    check(four.vertices().size(0) == 4 && close(four.volume(), 4.0),
          b + ": four vertices of area 4");
    // MATLAB R2024b: a vertex whose edges have a least singular value of 0.0014 goes at tol 0.0015
    const Polygon bump = test::boundary({{0, 0}, {1, 0.001}, {2, 0}, {2, 2}, {1, 2}, {0, 2}});
    check(bump.remove_collinear_points(0.0015).vertices().size(0) == 4,
          b + ": a small bump goes with the tolerance");
    check(bump.remove_collinear_points(0.001).vertices().size(0) == 5,
          b + ": and stays with a smaller one");
    // a U shape that is not star-shaped about its mean keeps its area (CORA's angle sort breaks it)
    const Polygon U = test::boundary(
        {{0, 0}, {3, 0}, {3, 3}, {2.5, 3}, {2.5, 0.5}, {0.5, 0.5}, {0.5, 3}, {0, 3}});
    check(close(U.remove_collinear_points().volume(), 4.0), b + ": a U shape keeps its area");
}

/// The region of a random polygon is unchanged.
void property(const std::string &b) {
    Rng rng(5);
    for (int k = 0; k < 4; ++k) {
        const Polygon P = test::random_polygon(rng, 3);
        const Polygon R = P.remove_collinear_points(1e-9);
        const Tensor X = test::random_points(rng, 200, -4, 4);
        check(P.contains(X).tensor().data() == R.contains(X).tensor().data(),
              b + ": the same points");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_case(b);
        property(b);
    });
    check(
        test::raises([] { test::unit_square().remove_collinear_points(-1.0); }, Error::wrong_value),
        "remove_collinear_points: a negative tolerance");
    {
        ChecksScope off(false);
        check(close(test::unit_square().remove_collinear_points().volume(), 1.0),
              "remove_collinear_points: the same with the checks off");
    }
    return test::finish("polygon remove_collinear_points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_polygon_hausdorff_distance - Polygon::hausdorff_distance
//
// Hand cases: a unit square against its shift by 1 (1), a point cloud, the empty polygon; the
// stated property on random polygons: the distance of a polygon to itself is 0, to a shifted copy
// at most the shift, and it is symmetric.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/hausdorffDist.m
// PROPERTY: contSet/@polygon/hausdorffDist.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "polygon_testing.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A square against its shift, against points and against the empty polygon.
void hand_cases(const std::string &b) {
    const Polygon square = test::unit_square();
    check(close(square.hausdorff_distance(square.plus(vec({1.0, 0.0}))), 1.0),
          b + ": the shift by 1");
    const Tensor points = Tensor::from_data({0.5, 0.5, 2.0, 0.5}, {2, 2});
    check(close(square.hausdorff_distance(points), 1.0), b + ": the point 1 beyond the edge");
    // CORALean Polygon.hausdorffDist_counterexample: the square is sqrt(1/2) from its center
    check(close(square.hausdorff_distance(Tensor({{0.5, 0.5}})), std::sqrt(0.5)),
          b + ": the center of the square");
    // the corners and the center: the farthest point is at the middle of an edge
    check(close(square.hausdorff_distance(
                    Tensor({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}, {0.5, 0.5}})),
                0.5),
          b + ": the corners and the center");
    const Polygon none = Polygon::empty();
    check(none.hausdorff_distance(none) == 0.0 && std::isinf(none.hausdorff_distance(square)),
          b + ": the empty polygon");
}

/// A polygon to itself, to a shifted copy, symmetric.
void properties(const std::string &b) {
    Rng rng(8);
    for (int k = 0; k < 4; ++k) {
        const Polygon P = test::random_polygon(rng, 3), Q = test::random_polygon(rng, 2);
        const Polygon moved = P.plus(vec({0.3, -0.4}));
        check(P.hausdorff_distance(P) == 0.0, b + ": to itself 0");
        check(P.hausdorff_distance(moved) <= 0.5 + 1e-9, b + ": at most the shift");
        check(close(P.hausdorff_distance(Q), Q.hausdorff_distance(P)), b + ": symmetric");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        properties(b);
    });
    check(test::raises([] { test::unit_square().hausdorff_distance(Tensor::zeros({2, 3})); },
                       Error::dimension_mismatch),
          "hausdorff_distance: points of three coordinates");
    {
        ChecksScope off(false);
        check(close(test::unit_square().hausdorff_distance(test::unit_square()), 0.0),
              "hausdorff_distance: the same with the checks off");
    }
    return test::finish("polygon hausdorff_distance");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

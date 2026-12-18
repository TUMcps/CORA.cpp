// test_polygon_enclose_points - Polygon::enclose_points
//
// Hand case: the corners of a square and an inner point give the square; the stated property on
// random clouds: the polygon holds every point and is convex.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/enclosePoints.m
// PROPERTY: contSet/@polygon/enclosePoints.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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

/// The corners and an inner point of a square, and random clouds.
void hulls(const std::string &b) {
    const Tensor corners = Tensor::from_data({0, 0, 2, 0, 2, 2, 0, 2, 1, 1}, {5, 2});
    const Polygon square = Polygon::enclose_points(corners);
    check(square.num_pieces() == 1 && close(square.volume(), 4.0), b + ": the square");
    Rng rng(3);
    for (int k = 0; k < 5; ++k) {
        const Tensor X = test::random_points(rng, 40, -3, 3);
        const Polygon hull = Polygon::enclose_points(X);
        check(hull.contains(X).all() && hull.is_convex(), b + ": the hull holds the cloud");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { hulls(b); });
    check(test::raises([] { Polygon::enclose_points(Tensor::zeros({3, 3})); },
                       Error::dimension_mismatch),
          "enclose_points: three coordinates");
    {
        ChecksScope off(false);
        check(close(Polygon::enclose_points(Tensor::from_data({0, 0, 1, 0, 0, 1}, {3, 2})).volume(),
                    0.5),
              "enclose_points: the same with the checks off");
    }
    return test::finish("polygon enclose_points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

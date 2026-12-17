// test_ellipsoid_polygon - Ellipsoid::polygon and Polygon(Ellipsoid)
//
// The stated property on random planar ellipsoids: the polygon lies in the ellipsoid, holds the
// points near its center and reaches its area up to the discretization; the constructor forwards;
// a wrong dimension, too few vertices and an empty ellipsoid are refused.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/polygon.m
// PROPERTY: contSet/@ellipsoid/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polygon/polygon.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The polygon is inside, holds the points near the center and has almost the area.
void polygon_property(const std::string &b) {
    Rng rng(9);
    const Ellipsoid E = test::random_ellipsoid(rng, 2);
    // 1. the polygon of 200 vertices, and the one of the constructor
    const Polygon pgon = E.polygon(200);
    check(Polygon(E, 200).num_pieces() == pgon.num_pieces(), b + ": the constructor forwards");
    // 2. points between the center and the boundary are inside
    const Tensor inside = test::ellipsoid_points(E, rng, 100, true);
    check(pgon.contains(inside * 0.9 + E.q() * 0.1).all(),
          b + ": the polygon holds the points near the center");
    // 3. the vertices lie in the ellipsoid, and the area is almost its area
    check(E.contains(pgon.vertices(), "exact", 1e-6).all(),
          b + ": the polygon lies in the ellipsoid");
    const double area = pgon.volume(), exact = E.volume().item();
    check(area <= exact + 1e-9 && area > 0.99 * exact, b + ": the polygon has almost the area");
}

/// A wrong dimension, too few vertices and an empty ellipsoid are refused; a point is a polygon;
/// the answer is the same with the checks off.
void checks() {
    check(test::raises([&] { Ellipsoid(Tensor::eye(3)).polygon(); }, Error::wrong_value),
          "polygon: dimension");
    check(test::raises([&] { Ellipsoid(Tensor::eye(2)).polygon(2); }, Error::wrong_value),
          "polygon: vertices");
    check(test::raises([&] { Ellipsoid::empty(2).polygon(); }, Error::empty_set), "polygon: empty");
    check(Ellipsoid(vec({1.0, 2.0}), Tensor::zeros({2, 2})).polygon().num_pieces() >= 0,
          "polygon: a point");
    const Ellipsoid E(Tensor::eye(2));
    const int64_t pieces = E.polygon(20).num_pieces();
    ChecksScope off(false);
    check(E.polygon(20).num_pieces() == pieces, "polygon: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { polygon_property(b); });
    checks();
    return test::finish("ellipsoid polygon");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

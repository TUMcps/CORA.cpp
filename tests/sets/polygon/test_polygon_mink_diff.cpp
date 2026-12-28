// test_polygon_mink_diff - mink_diff of a polygon
//
// The difference of rectangles and of an L-shaped polygon by hand-checked areas.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polygon/minkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/set.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The axis-aligned rectangle.
Polygon box(double x0, double y0, double x1, double y1) {
    return Polygon(Tensor({{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}));
}

/// Whether two polygons hold the same region (isequal takes no tolerance).
bool same(const Polygon &A, const Polygon &B) {
    return A.set_difference(B).volume() < 1e-9 && B.set_difference(A).volume() < 1e-9;
}

/// Differences with known results.
void differences(const std::string &b) {
    const Polygon P = box(0, 0, 4, 4), S = box(-1, -1, 1, 1);
    const Polygon D = P.mink_diff(S);
    check(std::abs(D.volume() - 4.0) < 1e-9 && same(D, box(1, 1, 3, 3)),
          b + ": a square by a square");
    check(same(P.mink_diff(box(0, 0, 2, 1)), box(0, 0, 2, 3)), b + ": a subtrahend off the origin");
    check(same(P.mink_diff(Tensor({1.0, 1.0})), box(-1, -1, 3, 3)), b + ": a point");
    check(S.mink_diff(P).volume() < 1e-12, b + ": too large a subtrahend leaves nothing");
    // an L-shaped polygon by a small square: two strips of width 1 that share a unit square
    const Polygon L = box(0, 0, 4, 2).unite(box(0, 0, 2, 4));
    const Polygon E = L.mink_diff(box(0, 0, 1, 1));
    check(std::abs(E.volume() - 5.0) < 1e-9, b + ": a nonconvex polygon");
    // CORA's counterexample: two squares apart, the difference is [0, 2] x [0, 5] (CORA: 11.25)
    const Polygon two = box(0, 0, 1, 1).unite(box(3, 0, 4, 1));
    check(std::abs(box(0, 0, 6, 6).mink_diff(two).volume() - 10.0) < 1e-9,
          b + ": a subtrahend of two regions");
    const Set F = P.mink_diff(Set(S).get());
    check(same(F.as<Polygon>(), D), b + ": through the set interface");
    check(test::raises([&] { P.mink_diff(Polygon::empty()); }, Error::wrong_value),
          b + ": an empty subtrahend");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    differences("eigen");
    ChecksScope off(false);
    check(box(0, 0, 2, 2).mink_diff(box(0, 0, 1, 1)).volume() > 0, "mink_diff with the checks off");
    return test::finish("polygon mink_diff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

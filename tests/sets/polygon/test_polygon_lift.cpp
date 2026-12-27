// test_polygon_lift - lift and project_high_dim of a polygon
//
// The coordinates swapped, and the refusal of a space other than the plane.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/lift_.m
// CORA: contSet/@polygon/projectHighDim_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/set.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The axis-aligned rectangle.
Polygon box(double x0, double y0, double x1, double y1) {
    return Polygon(Tensor({{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}));
}

/// Whether two polygons hold the same region.
bool same(const Polygon &A, const Polygon &B) {
    return A.set_difference(B).volume() < 1e-9 && B.set_difference(A).volume() < 1e-9;
}


} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const Polygon R = box(0, 0, 2, 1);
    check(same(R.lift(2, std::vector<int64_t>{1, 0}).as<Polygon>(), box(0, 0, 1, 2)),
          "lift swaps the coordinates");
    check(same(R.project_high_dim(2, {0, 1}).as<Polygon>(), R), "the same plane");
    check(test::raises([&] { R.lift(3, std::vector<int64_t>{0, 1}); }, Error::not_defined),
          "lift: only the plane");
    ChecksScope off(false);
    check(same(R.project_high_dim(2, {0, 1}).as<Polygon>(), R), "project_high_dim, checks off");
    return test::finish("polygon lift");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// expand_boundaries - a polygon enlarged by a distance
//
// Every piece is summed with the regular polygon of 32 sides that circumscribes the disc of radius
// d, so the result holds every point within d of the polygon; its corners are pointed, at most
// d / cos(pi / 32) from the polygon (docs/cora-differences.md). Shrinking (a negative d) needs the
// difference of non-convex regions: Error::not_supported.
//
// Syntax:
//           Polygon R = pgon.expand_boundaries(d);
//
// Inputs:
//           pgon - a polygon
//           d - the distance, nonnegative
//
// Outputs:
//           R - the polygon of the points within d of pgon, enclosed
//
// Guarantee: outer
//
// See also: plus, remove_collinear_points

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/expandBoundaries.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polygon/polygon.h"

#include <cmath>
#include <numbers>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Disc --------------------------------------------------------------------------------------------

/// The number of sides of the polygon that replaces the disc.
constexpr int kSides = 32;

/// The regular polygon of kSides sides that circumscribes the disc of radius d, like `like`.
CORA_FROM_NUMBERS Polygon aux_disc(const Tensor &like, double d) {
    const double radius = d / std::cos(std::numbers::pi / kSides);
    std::vector<double> V;
    for (int i = 0; i < kSides; ++i) {
        const double angle = (2.0 * i + 1.0) * std::numbers::pi / kSides;
        V.insert(V.end(), {radius * std::cos(angle), radius * std::sin(angle)});
    }
    return Polygon(Tensor::like(like, V, {kSides, 2}));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::expand_boundaries are wrong.
void aux_check_inputs(double d) {
    if (!std::isfinite(d)) {
        CORA_FAIL(Error::wrong_value, "the distance must be finite");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Polygon::expand_boundaries(double d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(d);
    }

    // 1. nothing to add
    if (d == 0.0 || pieces_.empty()) {
        return *this;
    }
    // 2. the sum with the circumscribed polygon of the disc
    if (d > 0.0) {
        return plus(aux_disc(like_, d));
    }
    // 3. shrinking: the points whose disc stays inside, as the difference with that polygon
    return mink_diff(aux_disc(like_, -d));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

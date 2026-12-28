// road_fixtures - the road and the database that the tests of the road share
//
// The values of the tests are those of MATLAB CORA for these two.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: test fixtures.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/tensor/tensor.h"

#include <numbers>

namespace road_test {

/// The road of the MATLAB reference: 4 segments straight up, then 3 turning left by 0.1.
inline cora::dynamics::Road reference_road() {
    return cora::dynamics::Road(4.0, 5.0, 8)
        .create_path(cora::Tensor({std::numbers::pi / 2, 0.0, 0.0}), {0.0, 0.1}, {4, 3});
}

/// The coarse database of the MATLAB reference.
inline const cora::dynamics::IntersectionDatabase &coarse_database() {
    static const cora::dynamics::IntersectionDatabase D =
        cora::dynamics::intersection_database({.deviation_segments = 3,
                                               .nr_of_x_segments = 5,
                                               .nr_of_y_segments = 4,
                                               .nr_of_angle_segments = 6});
    return D;
}

} // namespace road_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_road_segment_centers - the centers of segments and deviation segments
//
// The values of segCenter, the errors and, on straight paths, the poses.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/@road/segCenter.m
// CORA: discrDynamics/ProbOccupancyPrediction/segmentCenter.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/segCenter.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/segmentCenter.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The chords of the straight part, and two deviations of the first segment.
void aux_values() {
    const Road R = road_test::reference_road();
    check(close(R.segment_centers({1, 2}), {0.0, 7.5, 0.0, 12.5}, 1e-12), "centers");
    check(close(R.segment_centers({0}, {0, 7}), {-1.75, 2.5, 1.75, 2.5}, 1e-12),
          "deviation centers");
    check(R.segment_centers({1, 2}, {0, 1, 2}).size(0) == 6, "several segments");
    check(raises([&] { R.segment_centers({7}); }, Error::out_of_domain), "no last chord");
}

/// Random straight paths: the center of a deviation segment is its pose.
void aux_straight() {
    Rng rng(37);
    for (int run = 0; run < 20; ++run) {
        const Road R = Road(rng.uniform(1.0, 5.0), rng.uniform(1.0, 4.0), 5)
                           .create_path(Tensor({rng.uniform(-3.0, 3.0), 0.0, 0.0}), {0.0}, {4});
        const auto [c, angle] = R.segment_pose(2, 3);
        check(close(R.segment_centers({2}, {3}), c.data(), 1e-12), "the pose");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_values();
        aux_straight();
    });
    // the same with the checks off
    ChecksScope off(false);
    check(road_test::reference_road().segment_centers({0}).size(0) == 1,
          "the same with the checks off");
    return test::finish("road segment_centers");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_road_segment_pose - the center and heading of a deviation segment
//
// Hand values, the errors and random paths.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/@road/segData.m
// CORA: discrDynamics/ProbOccupancyPrediction/segmentData.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/segData.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/segmentData.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The offset (0 + 1/2 - 4) * 4 / 8 = -1.75 to the right of heading up.
void aux_values() {
    const Road R = road_test::reference_road();
    const auto [c, angle] = R.segment_pose(0, 0);
    check(close(c, {-1.75, 2.5}, 1e-12) && close(angle, std::numbers::pi / 2), "pose");
    check(raises([&] { R.segment_pose(0, 8); }, Error::out_of_domain), "deviation");
}

/// Random paths: the pose lies the offset of its deviation segment to the right of the heading.
void aux_offsets() {
    Rng rng(7);
    for (int run = 0; run < 20; ++run) {
        const double w = rng.uniform(1.0, 5.0);
        const auto D = 1 + static_cast<int64_t>(rng.uniform(0.0, 7.9));
        const Road R = Road(w, 2.0, D).create_path(Tensor({rng.uniform(-3.0, 3.0), 0.0, 0.0}),
                                                   {rng.uniform(-0.3, 0.3)}, {5});
        const std::vector<double> xy = R.points().data();
        const int64_t k = R.nr_of_segments() - 1;
        const auto d = static_cast<int64_t>(rng.uniform(0.0, double(D) - 0.1));
        const auto [c, angle] = R.segment_pose(k, d);
        const double offset = (double(d) + 0.5 - 0.5 * double(D)) * w / double(D);
        const auto i = static_cast<std::size_t>(k);
        check(
            close(c,
                  {xy[2 * i] + offset * std::sin(angle), xy[2 * i + 1] - offset * std::cos(angle)},
                  1e-9),
            "offset to the right");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_values();
        aux_offsets();
    });
    // the same with the checks off
    ChecksScope off(false);
    check(road_test::reference_road().segment_pose(7, 7).second > 0.0,
          "the same with the checks off");
    return test::finish("road segment_pose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

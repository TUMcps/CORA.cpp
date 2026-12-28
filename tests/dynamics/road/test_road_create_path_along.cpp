// test_road_create_path_along - paths along a maneuver
//
// The values of getSegmentsForManeuver with the headings atan2, the errors and random maneuvers.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/getSegmentsForManeuver.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/getSegmentsForManeuver.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A maneuver: the values of getSegmentsForManeuver, the headings atan2 of the chords.
void aux_maneuver() {
    const Road R =
        Road(4.0, 5.0, 8)
            .create_path_along(Tensor({0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0}),
                               Tensor({0.0, 0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 3.0, 3.0}));
    const std::vector<double> xy = R.points().data();
    const std::vector<double> x = {0, 5, 10, 15, 19.9, 24.9, 29.9, 34.9, 39.9, 40.9};
    const std::vector<double> y = {0, 0, 0.5, 1, 1.98, 2.49, 2.99, 3, 3, 3};
    check(R.nr_of_segments() == 10, "as many points as CORA");
    for (int k = 0; k < 10; ++k) {
        check(close(xy[2 * k], x[k], 1e-9) && close(xy[2 * k + 1], y[k], 1e-9), "maneuver point");
    }
    check(close(R.angles().data()[1], std::atan2(0.5, 5.0), 1e-9), "heading of a chord");
    check(
        raises([] { Road(1.0, 1.0, 1).create_path_along(Tensor({1.0, 0.0}), Tensor({0.0, 0.0})); },
               Error::wrong_value),
        "x increases");
}

/// Random maneuvers: the points but the last lie on the maneuver, x increasing.
void aux_random() {
    Rng rng(29);
    for (int run = 0; run < 10; ++run) {
        const double slope = rng.uniform(-0.4, 0.4);
        const Road R = Road(4.0, rng.uniform(1.0, 6.0), 8)
                           .create_path_along(Tensor({0.0, 30.0}), Tensor({0.0, 30.0 * slope}));
        const std::vector<double> xy = R.points().data();
        for (std::size_t k = 0; k + 2 < xy.size(); k += 2) {
            check(close(xy[k + 1], slope * xy[k], 1e-9) && xy[k + 2] > xy[k], "on the line");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_maneuver();
        aux_random();
    });
    // the same with the checks off
    ChecksScope off(false);
    check(Road(1.0, 1.0, 1)
                  .create_path_along(Tensor({0.0, 3.0}), Tensor({0.0, 0.0}))
                  .nr_of_segments() > 1,
          "the same with the checks off");
    return test::finish("road create_path_along");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

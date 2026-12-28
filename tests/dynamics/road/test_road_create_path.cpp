// test_road_create_path - paths of constant change of the heading
//
// The points of MATLAB, the errors and, on random paths, the recursion.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/@road/createPath.m
// CORA: discrDynamics/ProbOccupancyPrediction/getSegmentsForPath.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/road.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/createPath.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/getSegmentsForPath.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/road.m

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
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points, the constructor from them, and the errors.
void aux_values() {
    const Road R = road_test::reference_road();
    check(R.nr_of_segments() == 8, "points");
    const Road same(4.0, 5.0, 8, R.points(), R.angles());
    check(close(same.points(), R.points(), 0.0), "from the points");
    check(raises([] { Road(0.0, 1.0, 1); }, Error::wrong_value), "width");
    check(raises([&] { R.create_path(Tensor({0.0, 0.0}), {0.0}, {1}); }, Error::dimension_mismatch),
          "start");
}

/// Random paths: every chord has the segment length.
void aux_chords() {
    Rng rng(7);
    for (int run = 0; run < 20; ++run) {
        const double l = rng.uniform(0.5, 4.0);
        const Road R = Road(1.0, l, 1).create_path(
            Tensor({rng.uniform(-3.0, 3.0), rng.uniform(-9.0, 9.0), rng.uniform(-9.0, 9.0)}),
            {rng.uniform(-0.3, 0.3), 0.0}, {5, 3});
        const std::vector<double> xy = R.points().data();
        for (int64_t k = 0; k + 1 < R.nr_of_segments(); ++k) {
            const auto i = static_cast<std::size_t>(k);
            check(close(std::hypot(xy[2 * i + 2] - xy[2 * i], xy[2 * i + 3] - xy[2 * i + 1]), l),
                  "chord");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_values();
        aux_chords();
    });
    // the same with the checks off
    ChecksScope off(false);
    check(road_test::reference_road().nr_of_segments() == 8, "the same with the checks off");
    return test::finish("road create_path");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

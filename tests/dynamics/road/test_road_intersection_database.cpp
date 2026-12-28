// test_road_intersection_database - the tables of overlap probabilities
//
// The counts and radii of MATLAB, the errors, and entries in [0, 1] for random sizes.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/intersection/intersectionDatabase.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/intersection/intersectionDatabase.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

#include <cstddef>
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

/// The counts of 256 pairs of the first and last angle, x by y, as MATLAB computes them.
void aux_tables() {
    const IntersectionDatabase &D = road_test::coarse_database();
    check(close(D.angle_step, std::numbers::pi / 6) && close(D.x_step, 1.5298413863223275, 1e-12),
          "steps");
    check(close(D.r_car, 4.3019698330467691, 1e-12) && close(D.r_bicycle, 3.1135902820449006) &&
              close(D.r_ego, 2.7950849718747373) && close(D.r_comb_car, 4.8541219597368999) &&
              close(D.r_comb_bicycle, 3.6055512754639891),
          "radii");
    const std::vector<double> car = D.car.data(), bic = D.bicycle.data();
    const std::vector<double> car0 = {256, 224, 0,  0,  256, 224, 0, 0, 192, 168,
                                      0,   0,   96, 84, 0,   0,   0, 0, 0,   0};
    const std::vector<double> car5 = {256, 256, 70,  0,  256, 220, 37, 0, 200, 128,
                                      4,   0,   108, 35, 0,   0,   4,  0, 0,   0};
    const std::vector<double> bic1 = {256, 170, 0,  0, 228, 184, 0, 0, 124, 93,
                                      0,   0,   25, 4, 0,   0,   0, 0, 0,   0};
    for (std::size_t i = 0; i < 20; ++i) {
        check(car[i] * 256 == car0[i], "car, angle 0");
        check(car[100 + i] * 256 == car5[i], "car, angle 5");
        check(bic[20 + i] * 256 == bic1[i], "bicycle, angle 1");
    }
}

/// Random sizes: every entry is a share, and the pose of no offset always overlaps.
void aux_random() {
    Rng rng(43);
    for (int run = 0; run < 3; ++run) {
        const IntersectionDatabase D = intersection_database({.car_length = rng.uniform(3.0, 6.0),
                                                              .nr_of_x_segments = 3,
                                                              .nr_of_y_segments = 3,
                                                              .nr_of_angle_segments = 2});
        for (const double p : D.car.data()) {
            check(p >= 0.0 && p <= 1.0, "a share");
        }
        check(D.car.data()[0] == 1.0, "on top of each other");
    }
    check(raises([] { intersection_database({.car_width = 0.0}); }, Error::wrong_value), "width");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_tables();
    aux_random();
    // the same with the checks off
    ChecksScope off(false);
    check(road_test::coarse_database().car.size(0) == 6, "the same with the checks off");
    return test::finish("road intersection_database");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

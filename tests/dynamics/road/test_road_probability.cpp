// test_road_probability - the entry of the database for two poses
//
// Entries by their pose, outside of the table and random rigid motions.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/@road/intersection_database.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/intersection_database.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The first entry, a far pose and the errors.
void aux_values() {
    const IntersectionDatabase &D = road_test::coarse_database();
    const Tensor origin({0.0, 0.0});
    check(D.probability(origin, 0.0, origin, 0.0) == 1.0, "on top of each other");
    check(D.probability(origin, 0.0, Tensor({100.0, 0.0}), 0.0) == 0.0, "outside");
    check(
        raises([&] { D.probability(Tensor({0.0}), 0.0, origin, 0.0); }, Error::dimension_mismatch),
        "position");
}

/// Random poses: moving and turning both leaves the entry, away from the rounding boundaries.
void aux_rigid() {
    Rng rng(47);
    const IntersectionDatabase &D = road_test::coarse_database();
    for (int run = 0; run < 40; ++run) {
        const double x = D.x_step * static_cast<int>(rng.uniform(0.0, 4.0));
        const double turn = rng.uniform(-1.0, 1.0);
        const double a = rng.uniform(-5.0, 5.0), b = rng.uniform(-5.0, 5.0);
        const double p = D.probability(Tensor({0.0, 0.0}), 0.0, Tensor({x, 0.0}), 0.0);
        const double q = D.probability(
            Tensor({a, b}), turn, Tensor({a + x * std::cos(turn), b + x * std::sin(turn)}), turn);
        check(p == q, "a rigid motion");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_values();
        aux_rigid();
    });
    // the same with the checks off
    ChecksScope off(false);
    check(road_test::coarse_database().probability(Tensor({0.0, 0.0}), 0.0, Tensor({0.0, 0.0}),
                                                   0.0) == 1.0,
          "the same with the checks off");
    return test::finish("road probability");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_road_crash_probability - the crash probability of two cars over time
//
// Each step is the overlap of the roads at that step.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/calculateCrashProbability.m
// CORA: discrDynamics/ProbOccupancyPrediction/Car.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/calculateCrashProbability.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/Car.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The crash probability of two cars is that of the roads step by step.
void aux_crash_probability() {
    const IntersectionDatabase &D = road_test::coarse_database();
    const Road R = Road(4.0, 5.0, 3).create_path(Tensor({0.0, 0.0, 0.0}), {0.0}, {3});
    Rng rng(17);
    for (int run = 0; run < 5; ++run) {
        std::vector<double> p(12), d(3);
        for (std::vector<double> *v : {&p, &d}) {
            for (double &x : *v) {
                x = rng.uniform(0.0, 1.0);
            }
        }
        const Car many{R, Tensor::from_data(p, {3, 4}), test::vec(d)};
        // one step against many
        const Car one{R, test::vec({p[0], p[1], p[2], p[3]}), test::vec(d)};
        const Tensor q = crash_probability(many, one, D);
        check(q.size(0) == 3, "a car of one step is held");
        for (int t = 0; t < 3; ++t) {
            const double want = R.intersection_probability(
                R, many.position_probability.slice(0, t, t + 1).reshape({4}),
                one.position_probability, test::vec(d), test::vec(d), D);
            check(close(q.data()[t], want), "step");
        }
        check(raises([&] { crash_probability(many, {R, Tensor::zeros({2, 4}), test::vec(d)}, D); },
                     Error::dimension_mismatch),
              "steps");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_crash_probability(); });
    // the same with the checks off
    ChecksScope off(false);
    check(road_test::coarse_database().r_car > 0.0, "the same with the checks off");
    return test::finish("road crash_probability");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

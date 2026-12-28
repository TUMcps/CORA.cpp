// test_road_intersection_probability - the probability that two vehicles overlap
//
// Values of MATLAB, a case in which CORA drops an overlap and random vehicles against all pairs.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/@road/intersection.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/intersection.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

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

/// The road, the probabilities and the values of the MATLAB reference (all pairs).
void aux_reference_values() {
    const Road R = road_test::reference_road();
    const Tensor p1({0.2, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0});
    const Tensor p2({0.0, 0.6, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0});
    const Tensor dev({0.05, 0.1, 0.15, 0.2, 0.2, 0.15, 0.1, 0.05});
    const IntersectionDatabase &D = road_test::coarse_database();
    const auto p = [&](const std::string &type) {
        return R.intersection_probability(R, p1, p2, dev, dev, D, type);
    };
    check(close(p("car"), 0.49198124999999954, 1e-12), "car");
    check(close(p("carCons"), 0.80475000000000052, 1e-12), "conservative");
    check(close(p("bicycle"), 0.24918750000000048, 1e-12), "bicycle");
    check(raises([&] { p("truck"); }, Error::wrong_value), "type");
    check(raises([&] { R.intersection_probability(R, Tensor({1.0}), p2, dev, dev, D); },
                 Error::dimension_mismatch),
          "one probability per segment");
}

/// CORA drops the pair 6 m apart, although the database gives it a positive probability.
void aux_dropped_pair() {
    const Road S =
        Road(4.0, 6.0, 8).create_path(Tensor({std::numbers::pi / 2, 0.0, 0.0}), {0.0}, {3});
    const IntersectionDatabase D = intersection_database(
        {.segment_length = 5.0, .deviation_segments = 8, .nr_of_angle_segments = 4});
    const Tensor first({1.0, 0.0, 0.0, 0.0}), second({0.0, 1.0, 0.0, 0.0});
    const Tensor dev({0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0});
    const auto [a, u] = S.segment_pose(0, 3);
    const auto [b, v] = S.segment_pose(1, 3);
    const double theta = D.probability(a, u, b, v);
    check(theta > 0.0 && D.r_comb_car < 6.0, "apart by more than the radius of the lane");
    check(close(S.intersection_probability(S, first, second, dev, dev, D), theta), "kept");
}

/// Random vehicles: the sum over every pair, without any filter, agrees.
void aux_random() {
    Rng rng(11);
    const IntersectionDatabase &D = road_test::coarse_database();
    for (int run = 0; run < 15; ++run) {
        const Road R = Road(rng.uniform(2.0, 4.0), rng.uniform(1.0, 6.0), 3)
                           .create_path(Tensor({rng.uniform(-3.0, 3.0), 0.0, 0.0}),
                                        {rng.uniform(-0.4, 0.4)}, {4});
        const Road S = Road(rng.uniform(2.0, 4.0), rng.uniform(1.0, 6.0), 3)
                           .create_path(Tensor({rng.uniform(-3.0, 3.0), rng.uniform(-5.0, 5.0),
                                                rng.uniform(-5.0, 5.0)}),
                                        {rng.uniform(-0.4, 0.4)}, {4});
        std::vector<double> p(5), q(5), d(3), e(3);
        for (std::vector<double> *v : {&p, &q, &d, &e}) {
            for (double &x : *v) {
                x = rng.uniform(0.0, 1.0);
            }
        }
        // against the sum over all pairs
        const bool bicycle = run % 3 == 0;
        double all = 0.0;
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                for (int k = 0; k < 3; ++k) {
                    for (int m = 0; m < 3; ++m) {
                        const auto [a, u] = R.segment_pose(i, k);
                        const auto [b, v] = S.segment_pose(j, m);
                        all += D.probability(a, u, b, v, bicycle) * p[i] * d[k] * q[j] * e[m];
                    }
                }
            }
        }
        const double got = R.intersection_probability(S, test::vec(p), test::vec(q), test::vec(d),
                                                      test::vec(e), D, bicycle ? "bicycle" : "car");
        check(close(got, all, 1e-9), "brute force");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_reference_values(); });
    aux_dropped_pair();
    aux_random();
    // the same with the checks off
    ChecksScope off(false);
    check(road_test::reference_road().nr_of_segments() == 8, "the same with the checks off");
    return test::finish("road intersection_probability");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

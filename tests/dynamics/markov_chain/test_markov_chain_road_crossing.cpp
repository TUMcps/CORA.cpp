// test_markov_chain_road_crossing - a vehicle that yields to a road and then crosses it
//
//   HAND       the probabilities of priv_roadCrossingOptimized in MATLAB (without its threshold),
//              with and without a vehicle on the other road
//   PROPERTY   random crossing probabilities: nothing is lost
//   ERROR      a line off the road, too few probabilities

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulate.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulateOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_roadCrossing.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_roadCrossingOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_roadCrossingOptimized.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"
#include "traffic_fixtures.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const MarkovChain chain = test::traffic_chain(3);
    const Tensor Theta = test::traffic_interaction(3);
    // the vehicle ahead on the other road, one segment further in every step
    std::vector<Tensor> ahead;
    for (int64_t k = 1; k <= 3; ++k) {
        ahead.push_back(test::at_pair(3, {{(10 + k) * 3 + 1, 0.6}, {9, 0.4}}));
    }
    CrossingOptions options{.segment = 7, .probability = {0.2, 0.3, 0.4}, .other = ahead};
    const MarkovDistributions P = road_crossing(chain, test::traffic_problem(3, 3), Theta, options);
    check(close(test::ramp(P.time_point[0]), 12.5, 1e-9), "the start");
    check(close(test::ramp(P.time_point[1]), 13.657315157, 1e-9), "after one step");
    check(close(test::ramp(P.time_point[2]), 14.8522664938, 1e-9), "after two steps");
    options.other = std::nullopt;
    const MarkovDistributions F = road_crossing(chain, test::traffic_problem(3, 3), Theta, options);
    check(close(test::ramp(F.time_point[2]), 14.9158989882, 1e-9), "a free road");
    // random crossing probabilities: nothing is lost
    Rng rng(29);
    for (int run = 0; run < 5; ++run) {
        options.probability = {rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, 1)};
        const MarkovDistributions Q =
            road_crossing(chain, test::traffic_problem(3, 3), Theta, options);
        check(close(Q.time_point.back().sum().item(), 1.0, 1e-9), "nothing is lost");
    }
    const auto run = [&](const CrossingOptions &o) {
        road_crossing(chain, test::traffic_problem(3, 3), Theta, o);
    };
    check(raises([&] { run({.segment = 10, .probability = {0, 0, 0}}); }, Error::wrong_value) &&
              raises([&] { run({.segment = 3, .probability = {0.5}}); }, Error::wrong_value) &&
              raises([&] { run({.segment = 3, .probability = {0, 2, 0}}); }, Error::wrong_value),
          "refused: line, steps, probability");
    ChecksScope off(false);
    run({.segment = 1, .probability = {0.1, 0.1, 0.1}});
    check(true, "valid with checks off");
    return test::finish("markov_chain road_crossing");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

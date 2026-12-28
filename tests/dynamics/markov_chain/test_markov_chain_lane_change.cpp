// test_markov_chain_lane_change - a vehicle that may change its lane
//
//   HAND       the probabilities and stages of priv_laneChangingOptimized in MATLAB, its failing
//              call and its lost share repaired; CORA stores a time after the decision of its step
//   PROPERTY   random rates: nothing is lost between the lanes
//   ERROR      weights of another number, no vehicle behind

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChanging.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbability.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbabilityOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeEvolution.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivation.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivationOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDrivingOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangingOptimized.m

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
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The vehicles of the reference: at time k and lane l the pair (3 + 4 l + k, l - 1).
LaneChangeTraffic aux_traffic() {
    LaneChangeTraffic others;
    for (int64_t lane = 1; lane <= 3; ++lane) {
        std::vector<Tensor> &v = lane == 1 ? others.left : lane == 2 ? others.right : others.behind;
        for (int64_t k = 1; k <= 4; ++k) {
            v.push_back(test::at_pair(6, {{(3 + 4 * lane + k) * 6 + lane - 1, 1.0}}));
        }
    }
    return others;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const MarkovChain chain = test::traffic_chain(6);
    const Tensor Theta = test::traffic_interaction(6);
    const MarkovProblem problem = test::traffic_problem(6, 3);
    const LaneChange C = lane_change(chain, problem, Theta, aux_traffic());
    const std::vector<double> left{24.4440336404, 26.9746202127, 29.4832123181};
    const std::vector<double> right{0.0578699772924, 0.134870646473, 0.224322379565};
    for (std::size_t k = 0; k < 3; ++k) {
        const double change = C.probability[k];
        const Tensor &p = C.left.time_point[k];
        check(close(test::ramp(p) * (1 - change), left[k], 1e-9), "left lane");
        const Tensor moving = p.sum(1).expand_dims(1).matmul(problem.free_inputs->expand_dims(0));
        check(
            close(test::ramp(C.right.time_point[k]) + change * test::ramp(moving), right[k], 1e-9),
            "right lane");
    }
    const std::vector<double> stage = C.stage.data();
    check(close(stage[0], 0.997715658791, 1e-9) && close(stage[1], 0.00228434120891, 1e-9) &&
              close(stage[22], 0.992771644156, 1e-9) && close(stage[25], 0.00228434120891, 1e-9),
          "stages of the change");
    // random rates: the two lanes keep the whole probability
    Rng rng(31);
    for (int run = 0; run < 5; ++run) {
        const LaneChange Q = lane_change(chain, problem, Theta, aux_traffic(),
                                         {.rate = rng.uniform(0.05, 1.5), .duration = 0.6});
        const double total =
            Q.left.time_point.back().sum().item() + Q.right.time_point.back().sum().item();
        check(close(total, 1.0, 1e-9), "nothing is lost");
        check(close(Q.stage.sum(1), Tensor::ones({3}), 1e-12), "stages of the sum 1");
    }
    // no vehicle behind, and weights or rates that do not fit
    LaneChangeTraffic nobody = aux_traffic();
    nobody.behind.clear();
    check(
        raises([&] { lane_change(chain, problem, Theta, nobody); }, Error::dimension_mismatch) &&
            raises(
                [&] { lane_change(chain, problem, Theta, aux_traffic(), {.front_weights = {1}}); },
                Error::wrong_value),
        "refused: no vehicle behind, one weight");
    ChecksScope off(false);
    check(lane_change(chain, problem, Theta, aux_traffic()).probability.size() == 3, "checks off");
    return test::finish("markov_chain lane_change");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

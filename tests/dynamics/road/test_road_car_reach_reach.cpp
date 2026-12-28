// test_road_car_reach_reach - the Markov chain of a car from reachable sets, and the start script
//
//   PROPERTY   every cell that a run of car_reach reaches has a probability in the chain of the
//              reachable sets (up to the 3 of 125 runs that stay on the border of a cell)
//   HAND       the columns have the sum 1

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/carReach_reach.m
// CORA: discrDynamics/ProbOccupancyPrediction/start_carReach_reach.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/carReach_reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Four cells of position, velocities up to 20 m/s in four cells, two inputs.
CarParameters aux_small() {
    Rng rng(9);
    CarParameters p;
    p.segment_length = rng.uniform(4.5, 6.0);
    p.position_segments = 4;
    p.velocity_segments = 4;
    p.input_segments = 2;
    return p;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const CarAbstraction A = start_car_reach_reach(aux_small());
    const MarkovChain runs = car_reach(init_car(aux_small()));
    for (int64_t u = 0; u < 2; ++u) {
        const std::vector<double> R = A.chain.T(u).dense().data(), S = runs.T(u).dense().data();
        const std::vector<double> OR = A.chain.OT(u).dense().data(), OS = runs.OT(u).dense().data();
        int missed = 0;
        for (std::size_t k = 0; k < R.size(); ++k) {
            missed += (S[k] > 0.03 && R[k] == 0) ? 1 : 0;
            missed += (OS[k] > 0.03 && OR[k] == 0) ? 1 : 0;
        }
        check(missed == 0, "cells of the runs that the sets miss: " + std::to_string(missed));
        check(close(A.chain.T(u).dense().sum(0), Tensor::ones({17}), 1e-6), "columns of the sum 1");
    }
    // the interaction of the script and the refusals
    check(A.interaction.size(0) == 34, "interaction of the pairs");
    CarParameters wrong = aux_small();
    wrong.input_segments = 0;
    check(test::raises([&] { start_car_reach_reach(wrong); }, Error::wrong_value) &&
              test::raises([&] { init_car(wrong); }, Error::wrong_value),
          "no cells");
    ChecksScope off(false);
    check(car_reach_reach(init_car(aux_small())).nr_of_inputs() == 2, "valid with checks off");
    return test::finish("road car_reach_reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

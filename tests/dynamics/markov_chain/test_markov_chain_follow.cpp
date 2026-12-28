// test_markov_chain_follow - the probabilities of a known path
//
//   HAND       a step from cell 0 to cell 1: at its start and over it, with the input 1
//   ERROR      points and inputs that do not fit, the radius 0

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_autonomousDrivingOptimizedPosOnly.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cells [0, 1] and [1, 2] in both dimensions.
Partition aux_field() { return Partition(Tensor({{0.0, 2.0}, {0.0, 2.0}}), {2, 2}); }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    MarkovChain chain(aux_field());
    // two inputs
    chain.build(Tensor({{0.5, 0.5}}), Tensor({{0.5, 0.5}}), 1, 0);
    const Tensor points({{0.5, 0.5}, {1.5, 0.5}}), radius({0.5, 0.5});
    const MarkovDistributions P = chain.follow(points, radius, {1});
    check(close(P.time_point[0], {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}) &&
              close(P.time_interval[0], {0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0}),
          "cell 0, then both cells");
    check(test::raises([&] { chain.follow(points, radius, {1, 1}); }, Error::dimension_mismatch) &&
              test::raises([&] { chain.follow(points, radius, {2}); }, Error::wrong_value) &&
              test::raises([&] { chain.follow(points, radius * 0.0, {1}); }, Error::wrong_value),
          "refused: two inputs for one step, input 2, the radius 0");
    ChecksScope off(false);
    check(chain.follow(points, radius, {0}).time_point.size() == 1, "valid with checks off");
    return test::finish("markov_chain follow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

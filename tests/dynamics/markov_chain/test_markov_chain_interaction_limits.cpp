// test_markov_chain_interaction_limits - the limits that another vehicle leaves
//
//   PROPERTY   random matrices against the sums over the pairs of the other vehicle
//   ERROR      a matrix of another size, too few steps

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_vehicleFollowing.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_vehicleFollowingOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_vehicleFollowingOptimized.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(23);
    for (int run = 0; run < 5; ++run) {
        std::vector<double> theta, p;
        for (int k = 0; k < 36; ++k) {
            theta.push_back(rng.uniform(0.0, 1.0));
        }
        for (int k = 0; k < 6; ++k) {
            p.push_back(rng.uniform(0.0, 1.0));
        }
        // a random matrix and vehicle: the limit of a pair is its row times the probabilities
        const Tensor Theta = Tensor::from_data(theta, {6, 6});
        const Tensor L = interaction_limits(Theta, {Tensor::from_data(p, {3, 2})}, 1);
        for (std::size_t r = 0; r < 6; ++r) {
            double sum = 0;
            for (std::size_t c = 0; c < 6; ++c) {
                sum += theta[6 * r + c] * p[c];
            }
            check(close(L.data()[r], sum, 1e-12), "row by the pairs");
        }
    }
    // too few steps, a matrix of the wrong size, and without the checks
    const Tensor I = Tensor::eye(4), q = Tensor::ones({2, 2});
    check(
        raises([&] { interaction_limits(I, {q}, 2); }, Error::dimension_mismatch) &&
            raises([&] { interaction_limits(Tensor::eye(3), {q}, 1); }, Error::dimension_mismatch),
        "refused: steps, size");
    ChecksScope off(false);
    check(close(interaction_limits(I, {q}, 1).sum().item(), 4.0, 1e-12), "checks off");
    return test::finish("markov_chain interaction_limits");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

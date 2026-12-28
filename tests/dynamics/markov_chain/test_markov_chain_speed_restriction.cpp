// test_markov_chain_speed_restriction - the limits of the inputs that keep a speed profile
//
//   HAND       the sums of the columns and a weighted sum of the limits of priv_speedRestriction in
//              MATLAB with profile3 on 5 x 4 cells
//   PROPERTY   random constant profiles: shares in [0, 1] that fall with the input, more under a
//              higher velocity
//   ERROR      partitions, weights and decelerations that do not fit

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_speedRestriction.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_speedRestrictionOptimized.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_speedRestrictionOptimized.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/dynamics/partition/partition.h"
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
    const Partition states(Tensor({{0.0, 100.0}, {0.0, 20.0}}), {5, 4});
    const Partition inputs(Tensor({{-1.0, 1.0}}), {6});
    const Tensor L = speed_restriction(states, inputs, 0.5, curve_profile(16, 9.5, 60, 75));
    check(close(L.sum(0), {21.0, 13.1, 12.1, 10.3, 8.1, 7.15}, 1e-9), "sums of the columns");
    const std::vector<double> v = L.data();
    double weighted = 0;
    for (std::size_t k = 0; k < v.size(); ++k) {
        weighted += double(k + 1) * v[k];
    }
    check(close(weighted, 3384.2, 1e-9), "the cells as in MATLAB");
    // random velocities: shares, monotone in the input and in the velocity
    Rng rng(17);
    for (int run = 0; run < 8; ++run) {
        const double low = rng.uniform(5.0, 12.0);
        const Tensor A = speed_restriction(states, inputs, 0.5, constant_profile(low));
        const Tensor B = speed_restriction(states, inputs, 0.5, constant_profile(low + 4));
        check(A.min().item() >= 0 && A.max().item() <= 1 + 1e-12, "shares");
        check(A.slice(1, 1, 6).subtract(A.slice(1, 0, 5)).max().item() <= 1e-12, "monotone");
        check(A.subtract(B).max().item() <= 1e-12, "a higher velocity allows no less");
    }
    const SpeedProfile any = constant_profile(10);
    check(raises([&] { speed_restriction(inputs, inputs, 0.5, any); }, Error::dimension_mismatch) &&
              raises([&] { speed_restriction(states, inputs, 0.0, any); }, Error::wrong_value) &&
              raises([&] { speed_restriction(states, inputs, 0.5, any, {.weights = {1.0}}); },
                     Error::wrong_value),
          "refused: dimensions, step, weights");
    ChecksScope off(false);
    check(speed_restriction(states, inputs, 0.5, any, {.bicycle = true}).size(0) == 21,
          "valid with checks off");
    return test::finish("markov_chain speed_restriction");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

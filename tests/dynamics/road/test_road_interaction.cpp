// test_road_interaction - the interaction matrix of a follower and a leader
//
// The matrix of MATLAB, the errors and the weights of random partitions.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/interaction/interaction.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/interaction/interaction.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interaction matrix of MATLAB: size, sum, and its entries of the outside.
void aux_interaction() {
    const Partition states(
        std::vector<std::vector<double>>{{0.0, 10.0, 20.0, 30.0, 40.0}, {0.0, 4.0, 8.0}});
    const Partition inputs(std::vector<std::vector<double>>{{-1.0, 0.0, 1.0}});
    const Tensor theta = interaction(states, inputs, 0.5);
    check(theta.size(0) == 18 && theta.size(1) == 18, "size (N + 1) U");
    check(close(theta.sum(0).sum(0).item(), 175.00989999999999, 1e-9), "sum of MATLAB");
    const std::vector<double> values = theta.data();
    check(std::count_if(values.begin(), values.end(), [](double v) { return v != 0.0; }) == 274,
          "entries of MATLAB");
    check(raises([&] { interaction(inputs, inputs, 0.5); }, Error::dimension_mismatch), "states");
}

/// Random partitions: every weight lies in [0, 1].
void aux_weights() {
    Rng rng(59);
    for (int run = 0; run < 3; ++run) {
        const double l = rng.uniform(2.0, 20.0), v = rng.uniform(2.0, 10.0);
        const Partition states(std::vector<std::vector<double>>{{0.0, l, 2 * l}, {0.0, v}});
        const Partition inputs(std::vector<std::vector<double>>{{-1.0, -0.3, 0.3, 1.0}});
        for (const double w : interaction(states, inputs, rng.uniform(0.1, 1.0)).data()) {
            check(w >= 0.0 && w <= 1.0 + 1e-12, "a weight");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_interaction();
        aux_weights();
    });
    // the same with the checks off
    ChecksScope off(false);
    check(interaction(Partition(std::vector<std::vector<double>>{{0.0, 1.0}, {0.0, 1.0}}),
                      Partition(std::vector<std::vector<double>>{{-1.0, 1.0}}), 1.0)
                  .size(0) == 2,
          "the same with the checks off");
    return test::finish("road interaction");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

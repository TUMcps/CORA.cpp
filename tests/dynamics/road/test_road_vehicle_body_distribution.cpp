// test_road_vehicle_body_distribution - probabilities spread over the body of a vehicle
//
// Mass in wide new cells, hand values and the errors.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/vehicleBodyDistribution.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/vehicleBodyDistribution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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

/// Spreading keeps the mass that stays in the new cells; all of it if they are wide enough.
void aux_spread() {
    Rng rng(3);
    const Partition old_cells(std::vector<std::vector<double>>{{-2.0, -1.0, 0.0, 1.0, 2.0}});
    const Partition wide(std::vector<std::vector<double>>{{-5.0, -2.0, 0.0, 2.0, 5.0}});
    for (int run = 0; run < 10; ++run) {
        std::vector<double> p(4);
        double mass = 0.0;
        for (double &x : p) {
            x = rng.uniform(0.0, 1.0);
            mass += x;
        }
        const Tensor q =
            vehicle_body_distribution(old_cells, wide, rng.uniform(0.0, 4.0), test::vec(p));
        check(close(q.sum(0).item(), mass, 1e-12), "mass");
    }
}

/// A cell widened by its own width: a quarter, a half and a quarter; the errors.
void aux_values() {
    const Partition cells(std::vector<std::vector<double>>{{0.0, 1.0}});
    const Partition three(std::vector<std::vector<double>>{{-0.5, 0.0, 1.0, 1.5}});
    check(close(vehicle_body_distribution(cells, three, 1.0, Tensor({1.0})), {0.25, 0.5, 0.25}),
          "shares");
    check(raises([&] { vehicle_body_distribution(cells, three, -1.0, Tensor({1.0})); },
                 Error::wrong_value),
          "stretch");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_spread();
        aux_values();
    });
    // the same with the checks off
    ChecksScope off(false);
    check(vehicle_body_distribution(Partition(std::vector<std::vector<double>>{{0.0, 1.0}}),
                                    Partition(std::vector<std::vector<double>>{{0.0, 1.0}}), 0.0,
                                    Tensor({1.0}))
                  .size(0) == 1,
          "the same with the checks off");
    return test::finish("road vehicle_body_distribution");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

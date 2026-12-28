// test_road_deviation_probability - where across the lane a vehicle drives
//
// The values of MATLAB, the errors and the mass of random lane changes.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/@road/deviationProbability.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/deviationProbability.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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

/// The deviations of CORA and their mass.
void aux_deviations() {
    const Road R(4.0, 5.0, 8);
    const Tensor lane = Tensor::from_data(
        {0, 0, .5, .5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}, {2, 11});
    const DeviationProbability q = R.deviation_probability(lane);
    check(close(q.left,
                {0, 0, 0.03, 0.16, 0.29666666666666669, 0.30333333333333334, 0.17333333333333334,
                 0.03666666666666666, 0, 0, 0, 0, 0, 0, 0, 0},
                1e-12),
          "left");
    check(close(q.right.slice(0, 1, 2), {0, 0, 1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6, 0, 0}, 1e-12),
          "right");
    check(
        // the same spread over the body
        close(q.displayed_left.slice(0, 0, 1),
              {0.011428571428571432, 0.060380952380952424, 0.13723809523809521, 0.20038095238095238,
               0.22114285714285714, 0.19428571428571428, 0.12580952380952379},
              1e-12),
        "displayed");
    const DeviationProbability steady = R.deviation_probability(1);
    check(close(steady.displayed_left,
                {0.047619047619047658, 0.1333333333333333, 0.20476190476190476, 0.22857142857142856,
                 0.20476190476190476, 0.1333333333333333, 0.047619047619047658},
                1e-12),
          "steady");
    check(!steady.right.defined(), "no other lane");
    check(raises([] { Road(4.0, 5.0, 4).deviation_probability(1); }, Error::not_supported),
          "8 segments only");
    check(raises([&] { R.deviation_probability(Tensor({1.0})); }, Error::dimension_mismatch),
          "shape");
}

/// Random lane changes: the 16 cells hold the mass of the states.
void aux_mass() {
    Rng rng(53);
    const Road R(4.0, 5.0, 8);
    for (int run = 0; run < 5; ++run) {
        std::vector<double> lc(11);
        double mass = 0.0;
        for (double &v : lc) {
            v = rng.uniform(0.0, 1.0);
            mass += v;
        }
        const DeviationProbability q = R.deviation_probability(test::vec(lc).reshape({1, 11}));
        check(close(q.left.sum(1).item() + q.right.sum(1).item(), mass, 1e-12), "mass");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_deviations();
        aux_mass();
    });
    // the same with the checks off
    ChecksScope off(false);
    check(Road(4.0, 5.0, 8).deviation_probability(1).left.size(1) == 8,
          "the same with the checks off");
    return test::finish("road deviation_probability");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

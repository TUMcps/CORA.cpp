// test_road_rot2d - points turned about the origin
//
// A quarter turn, turned back and the errors.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/intersection/rot2d.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/intersection/rot2d.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <numbers>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A quarter turn, random turns and back, and the errors.
void aux_turns() {
    check(close(rot2d(std::numbers::pi / 2, Tensor({{1.0}, {0.0}})), {0.0, 1.0}, 1e-12), "turn");
    Rng rng(61);
    for (int run = 0; run < 10; ++run) {
        const double t = rng.uniform(-3.0, 3.0);
        const Tensor v({{rng.uniform(-2.0, 2.0)}, {rng.uniform(-2.0, 2.0)}});
        check(close(rot2d(-t, rot2d(t, v)), v, 1e-12), "turned back");
    }
    check(raises([] { rot2d(1.0, Tensor({1.0, 0.0})); }, Error::dimension_mismatch), "rows");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_turns(); });
    // the same with the checks off
    ChecksScope off(false);
    check(close(rot2d(0.0, Tensor({{1.0}, {0.0}})), {1.0, 0.0}), "the same with the checks off");
    return test::finish("road rot2d");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

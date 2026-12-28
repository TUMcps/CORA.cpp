// test_road_display - the text and the record of a road
//
// The fields of the MATLAB reference road.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/@road/display.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The block names the segments; random roads print their sizes.
void aux_text() {
    const Road R = road_test::reference_road();
    check(R.display().find("8 segments") != std::string::npos, "display");
    check(R.record().type == "Road" && R.record().fields.size() == 5, "record");
    Rng rng(31);
    for (int run = 0; run < 5; ++run) {
        const auto n = static_cast<int64_t>(rng.uniform(1.0, 6.0));
        const Road S = Road(2.0, 1.0, 3).create_path(Tensor({0.0, 0.0, 0.0}), {0.1}, {n});
        check(S.display().find(std::to_string(n + 1) + " segments") != std::string::npos,
              "segments");
    }
    check(raises([] { Road(-1.0, 1.0, 1).display(); }, Error::wrong_value), "no such road");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_text(); });
    // the same with the checks off
    ChecksScope off(false);
    check(!road_test::reference_road().display().empty(), "the same with the checks off");
    return test::finish("road display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

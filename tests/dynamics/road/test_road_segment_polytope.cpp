// test_road_segment_polytope - the quadrilateral of a deviation segment
//
// It holds the pose on straight parts; the last segment is degenerate.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/@road/segPolytope.m
// CORA: discrDynamics/ProbOccupancyPrediction/getPolytopeForSegment.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/segPolytope.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/getPolytopeForSegment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The corners of the first segment, the degenerate last one and the errors.
void aux_values() {
    const Road R = road_test::reference_road();
    const sets::Interval box = R.segment_polytope(0, 0).interval();
    check(close(box.inf(), {-2.0, 0.0}, 1e-12) && close(box.sup(), {-1.5, 5.0}, 1e-12), "box");
    check(R.segment_polytope(7, 0).is_v_rep(), "the last segment is degenerate");
    check(raises([&] { R.segment_polytope(8, 0); }, Error::out_of_domain), "segment");
}

/// Random straight paths: the quadrilateral holds the center of its deviation segment.
void aux_holds_pose() {
    Rng rng(41);
    for (int run = 0; run < 20; ++run) {
        const Road R = Road(rng.uniform(1.0, 5.0), rng.uniform(1.0, 4.0), 4)
                           .create_path(Tensor({rng.uniform(-3.0, 3.0), 0.0, 0.0}), {0.0}, {3});
        const auto [c, angle] = R.segment_pose(1, 2);
        check(R.segment_polytope(1, 2).contains(c, "exact", 1e-9).all(), "inside");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_values();
        aux_holds_pose();
    });
    // the same with the checks off
    ChecksScope off(false);
    check(road_test::reference_road().segment_polytope(0, 0).dim() == 2,
          "the same with the checks off");
    return test::finish("road segment_polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

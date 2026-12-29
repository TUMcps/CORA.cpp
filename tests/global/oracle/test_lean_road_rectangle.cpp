// test_lean_road_rectangle - the separating axis test of two rectangles against CORALean
//
// Bit for bit at nearest, with the machine's cosine and sine. CORALean proves at the reals that
// rectangles reported apart are disjoint (`Road.rectangleIsIntersecting_disjoint`). A certificate
// of the kind `one-sided`.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: discrDynamics/ProbOccupancyPrediction/intersection/Rectangle.m [one-sided]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

Tensor aux_wire(const Rectangle &R) {
    return Tensor::from_data({R.width, R.height, R.orientation, R.position[0], R.position[1]}, {5});
}

void aux_rectangles(oracle::Random &rnd) {
    int apart = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const auto draw = [&rnd] {
            return Rectangle{rnd.uniform(0.2, 2.0),
                             rnd.uniform(0.2, 2.0),
                             rnd.scalar(),
                             {rnd.scalar(), rnd.scalar()}};
        };
        const Rectangle a = draw(), b = draw();
        const bool mine = a.is_intersecting(b);
        apart += mine ? 0 : 1;
        oracle::check("rectangle", mine,
                      lean::ask("road.rectangle",
                                {{"a", lean::Wire(aux_wire(a))}, {"b", lean::Wire(aux_wire(b))}})
                          .get<bool>("value"));
    }
    test::check(apart > 0, "rectangle: no pair apart");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("road.rectangle")) {
        return test::finish("lean road rectangle");
    }
    oracle::run("road.rectangle", aux_rectangles);
    return test::finish("lean road rectangle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

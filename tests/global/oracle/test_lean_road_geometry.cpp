// test_lean_road_geometry - the segments of a lane and paths against CORALean
//
// Bit for bit at nearest, with the machine's cosine and sine. CORALean proves at the reals that
// rot2d turns by the angle (`Road.rot2dFloat_rotates`), the centers of the segments lie across the
// lane inside it (`Road.segCenterFloat_in_lane`, `Road.segDataFloat_in_lane`), the corners cut the
// lane into segments of one width (`Road.segPolytopeFloat_tiles`), a created path steps by the
// segment length (`Road.createPathFloat_steps`) and the interaction matrix holds every block entry
// (`Road.convertInteractionMatrix_entry`). Certificates of the kind `reals`.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: discrDynamics/ProbOccupancyPrediction/intersection/rot2d.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@road/segCenter.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/segmentCenter.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@road/segData.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/segmentData.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@road/segPolytope.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/getPolytopeForSegment.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/@road/createPath.m [reals]
// ORACLE: discrDynamics/ProbOccupancyPrediction/interaction/convertInteractionMatrix.m [reals]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void aux_same(const std::string &what, const Tensor &mine, const lean::Reply &reply,
              const char *key = "P") {
    oracle::check(what, mine, reply.get<lean::Tensor>(key));
}

/// A curved path of five pieces from a random start.
Road aux_road(oracle::Random &rnd, int64_t deviations) {
    const Road empty(1.0 + rnd.uniform(0.0, 3.0), 2.0, deviations);
    const Tensor start = rnd.point(3);
    return empty.create_path(start, {0.0, 0.2, -0.3}, {2, 2, 1});
}

void aux_rot2d(oracle::Random &rnd) {
    for (int trial = 0; trial < 5; ++trial) {
        const double theta = rnd.scalar();
        const Tensor points = rnd.matrix(2, 4);
        aux_same("rot2d", rot2d(theta, points),
                 lean::ask("road.rot2d", {{"theta", theta}, {"points", lean::Wire(points)}}));
    }
}

void aux_create_path(oracle::Random &rnd) {
    const Road empty(2.0, 1.5, 4);
    const Tensor start = rnd.point(3);
    const std::vector<double> turns{0.1, -0.25, 0.0};
    const std::vector<int64_t> steps{3, 2, 4};
    const Road path = empty.create_path(start, turns, steps);
    const lean::Reply r =
        lean::ask("road.createPath", {{"start", lean::Wire(start)},
                                      {"turns", lean::Wire(Tensor::from_data(turns, {3}))},
                                      {"steps", steps},
                                      {"length", 1.5}});
    aux_same("createPath points", path.points(), r);
    aux_same("createPath angles", path.angles().reshape({path.nr_of_segments(), 1}), r, "angles");
}

/// The request of one segment of the road.
lean::Reply aux_segment(const char *op, const Road &road, int64_t i, int64_t d) {
    return lean::ask(op, {{"points", lean::Wire(road.points())},
                          {"angles", lean::Wire(road.angles().reshape({road.nr_of_segments(), 1}))},
                          {"width", road.width()},
                          {"count", road.nr_of_deviations()},
                          {"segment", i},
                          {"deviation", d}});
}

void aux_segments(oracle::Random &rnd) {
    for (const int64_t deviations : {1, 4, 8}) {
        const Road road = aux_road(rnd, deviations);
        const int64_t last = road.nr_of_segments() - 1;
        for (int64_t i = 0; i <= last; ++i) {
            for (int64_t d = 0; d < deviations; ++d) {
                const std::string at = std::to_string(i) + "," + std::to_string(d);
                if (i < last) {
                    aux_same("segCenter " + at, road.segment_centers({i}, {d}),
                             aux_segment("road.segCenter", road, i, d));
                }
                const auto [center, heading] = road.segment_pose(i, d);
                aux_same("segData " + at, center.reshape({1, 2}),
                         aux_segment("road.segData", road, i, d));
                test::check(heading == road.angles().data()[std::size_t(i)], "segData heading");
                aux_same("segPolytope " + at, road.segment_polytope(i, d).V(),
                         aux_segment("road.segPolytope", road, i, d));
            }
        }
    }
}

void aux_convert(oracle::Random &rnd) {
    const int64_t Uf = 2, Ul = 3, Nf = 4, Nl = 2;
    const Tensor blocks = rnd.matrix(Uf * Ul, Nf * Nl);
    aux_same("convertInteractionMatrix",
             convert_interaction_matrix(blocks.reshape({Uf, Ul, Nf, Nl})),
             lean::ask("road.convertInteractionMatrix",
                       {{"blocks", lean::Wire(blocks)}, {"Uf", Uf}, {"Ul", Ul}, {"Nf", Nf}, {"Nl", Nl}}));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("road.rot2d")) {
        return test::finish("lean road geometry");
    }
    oracle::run("road.rot2d", aux_rot2d);
    oracle::run("road.createPath", aux_create_path);
    oracle::run("road.segPolytope", aux_segments);
    oracle::run("road.convertInteractionMatrix", aux_convert);
    return test::finish("lean road geometry");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

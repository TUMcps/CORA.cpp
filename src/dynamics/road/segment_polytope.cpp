// segment_polytope - the quadrilateral of a deviation segment as a polytope
//
// Its corners lie on the lateral offsets (d - D/2) w / D and (d + 1 - D/2) w / D at the start and
// at the end of the segment, each across the heading there. The last segment is its own end.
//
// Syntax:
//           Polytope P = R.segment_polytope(segment, deviation);
//
// Inputs:
//           R - a road
//           segment - 0 ... N - 1
//           deviation - 0 ... D - 1
//
// Outputs:
//           P - the vertex polytope of the corners (4, 2): left and right at the start, then at
//               the end
//
// See also: cora/dynamics/road/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/segPolytope.m
// CORA: discrDynamics/ProbOccupancyPrediction/getPolytopeForSegment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/road/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

sets::Polytope Road::segment_polytope(int64_t segment, int64_t deviation) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_indices({segment}, nr_of_segments(), "segment");
        priv_check_indices({deviation}, deviations_, "deviation segment");
    }

    // 1. the corners at the start and at the end, each across the heading there
    const auto i = std::size_t(segment);
    const std::size_t end = segment + 1 < nr_of_segments() ? i + 1 : i;
    const double step = width_ / double(deviations_);
    // 2. the two corners at each end
    std::vector<double> corners;
    // 3. left and right across the heading there
    for (const std::size_t k : {i, end}) {
        const double across = angle_[k] - 0.5 * std::numbers::pi;
        for (int side = 0; side < 2; ++side) {
            const double offset = double(deviation + side) - 0.5 * double(deviations_);
            corners.push_back(x_[k] + offset * (std::cos(across) * step));
            corners.push_back(y_[k] + offset * (std::sin(across) * step));
        }
    }
    // 4. their hull
    return sets::Polytope(Tensor::like(like_, corners, {4, 2}));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

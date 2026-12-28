// basic - the points and headings of a road, the corners and radius of a rectangle
//
// Syntax:
//           Tensor p = R.points();
//           Tensor a = R.angles();
//           Tensor V = body.vertices();
//           double r = body.radius();
//
// Inputs:
//           R - a road
//           body - a rectangle of width, height, orientation and center
//
// Outputs:
//           p - the start points of the segments (N, 2)
//           a - their headings (N)
//           V - the corners (4, 2)
//           r - half the diagonal
//
// See also: cora/dynamics/road/road.h

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/road.m
// CORA: discrDynamics/ProbOccupancyPrediction/intersection/Rectangle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/private/priv.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //


// =========================================  points  ========================================= //
// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

/// The start points of the segments (N, 2).
Tensor Road::points() const {
    std::vector<double> xy;
    for (std::size_t k = 0; k < x_.size(); ++k) {
        xy.push_back(x_[k]);
        xy.push_back(y_[k]);
    }
    return Tensor::like(like_, xy, {nr_of_segments(), 2});
}


// =========================================  angles  ========================================= //
// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

/// The headings of the segments (N).
Tensor Road::angles() const { return Tensor::like(like_, angle_, {nr_of_segments()}); }


// ========================================  vertices  ======================================== //
// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

/// The four corners (4, 2).
CORA_FROM_NUMBERS Tensor Rectangle::vertices() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rectangle(*this);
    }

    // 1. the corners, turned and moved
    const Corners corners = priv_corners(*this);
    return Tensor::from_data(std::vector<double>(corners.begin(), corners.end()), {4, 2});
}


// =========================================  radius  ========================================= //
// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

/// The distance of the corners from the center.
double Rectangle::radius() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_rectangle(*this);
    }

    // 1. half the diagonal
    return std::sqrt(width * width / 4.0 + height * height / 4.0);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

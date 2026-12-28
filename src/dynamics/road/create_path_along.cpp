// create_path_along - the path along a maneuver of points in steps of about the segment length
//
// The maneuver is resampled every 0.1 m in x; from each path point the next is the sample whose
// distance is closest to the segment length, and a last point 1 m ahead points at the end of the
// maneuver. The heading of a point is that of the segment to the next, 0 for the last.
//
// Syntax:
//           Road P = R.create_path_along(x, y);
//
// Inputs:
//           R - a road
//           x - the positions of the maneuver along x (M), M >= 2, increasing
//           y - its positions across (M)
//
// Outputs:
//           P - the road
//
// See also: cora/dynamics/road/road.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/getSegmentsForManeuver.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Points of a polyline.
struct Line {
    std::vector<double> x, y;
};

/// The maneuver sampled every 0.1 m in x, linearly between its points.
Line aux_resample(const Line &maneuver) {
    const double first = maneuver.x.front();
    const auto count =
        int64_t(std::floor((maneuver.x.back() - first) / 0.1 * (1.0 + 4.0 * machine_eps()))) + 1;
    Line fine;
    std::size_t k = 0;
    for (int64_t i = 0; i < count; ++i) {
        const double x = first + 0.1 * double(i);
        while (k + 2 < maneuver.x.size() && x > maneuver.x[k + 1]) {
            ++k;
        }
        const double share = (x - maneuver.x[k]) / (maneuver.x[k + 1] - maneuver.x[k]);
        fine.x.push_back(x);
        fine.y.push_back(maneuver.y[k] + share * (maneuver.y[k + 1] - maneuver.y[k]));
    }
    return fine;
}

/// The points of the path: the sample whose distance to the last is closest to `length`, as long
/// as one comes before the last sample.
Line aux_walk(const Line &fine, double length) {
    Line path{{fine.x.front()}, {fine.y.front()}};
    std::size_t at = 0;
    while (true) {
        double error = std::numeric_limits<double>::infinity();
        std::size_t i = at + 1;
        for (; i < fine.x.size(); ++i) {
            const double distance = std::hypot(fine.x[i] - fine.x[at], fine.y[i] - fine.y[at]);
            if (std::abs(distance - length) > error) {
                break;
            }
            error = std::abs(distance - length);
        }
        if (i >= fine.x.size()) {
            return path;
        }
        at = i - 1;
        path.x.push_back(fine.x[at]);
        path.y.push_back(fine.y[at]);
    }
}

/// The last point: 1 m from the last one of the path towards the end of the maneuver.
void aux_extrapolate(Line &path, double end_x, double end_y) {
    const double dx = end_x - path.x.back();
    const double dy = end_y - path.y.back();
    const double norm = std::hypot(dx, dy);
    path.x.push_back(path.x.back() + dx / norm);
    path.y.push_back(path.y.back() + dy / norm);
}


/// The headings of the chords of the path, 0 for the last point.
std::vector<double> aux_headings(const Line &path) {
    std::vector<double> angle(path.x.size(), 0.0);
    for (std::size_t k = 0; k + 1 < path.x.size(); ++k) {
        angle[k] = std::atan2(path.y[k + 1] - path.y[k], path.x[k + 1] - path.x[k]);
    }
    return angle;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the maneuver has two points or more with x increasing.
void aux_check_inputs(const Tensor &x, const Tensor &y) {
    if (!(x.ndim() == 1 && y.ndim() == 1 && x.size(0) == y.size(0) && x.size(0) >= 2)) {
        CORA_FAIL(Error::dimension_mismatch, "x and y must be (M) with M >= 2");
    }
    const std::vector<double> v = x.data();
    if (std::adjacent_find(v.begin(), v.end(), [](double a, double b) { return !(a < b); }) !=
        v.end()) {
        CORA_FAIL(Error::wrong_value, "the positions x of a maneuver must increase strictly");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Road Road::create_path_along(const Tensor &x, const Tensor &y) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, y);
    }

    // 1. the maneuver in small steps
    const Line maneuver{x.data(), y.data()};
    const Line fine = aux_resample(maneuver);
    // 2. points about one segment length apart, and one more towards the end
    Line path = aux_walk(fine, segment_length_);
    aux_extrapolate(path, maneuver.x.back(), maneuver.y.back());
    // 3. the road with the headings of the chords
    Road road(width_, segment_length_, deviations_);
    road.like_ = Tensor::like(x, {}, {0});
    road.angle_ = aux_headings(path);
    // 4. and its points
    road.x_ = std::move(path.x);
    road.y_ = std::move(path.y);
    return road;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

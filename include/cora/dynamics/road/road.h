// road - a path of straight segments with lanes cut into lateral deviation segments
//
//           segment k from point p_k with heading a_k to point p_(k+1)
//
// Segments are numbered 0, ..., N-1 with N the number of points; the last has no end, so it is its
// own end. The lane of width w is cut across into D deviation segments 0, ..., D-1, segment d at
// the lateral offset (d + 1/2 - D/2) w / D to the right of the heading.
//
// Syntax:
//           Road R(width, segment_length, nr_of_deviations);
//           Road R(width, segment_length, nr_of_deviations, points, angles);
//
// Inputs:
//           width - the width of the lane [m], positive and finite
//           segment_length - the length of a segment [m], positive and finite
//           nr_of_deviations - the number of deviation segments, at least 1
//           points - the start points of the segments (N, 2), finite
//           angles - their headings (N), radians
//
// Outputs:
//           R - the road; without points it has no path yet
//
// See also: cora/dynamics/road/occupancy.h, cora/global/plot/road.h
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapter 5.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@road/road.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"

#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

/// The deviation probabilities of a lane change (steps, ...), or of constant driving (runs, ...).
struct DeviationProbability {
    /// Of the deviation segments of the left lane (steps, 8).
    Tensor left;
    /// The same spread over the width of the vehicle body (steps, 7).
    Tensor displayed_left;
    /// Of the deviation segments of the right lane (steps, 8); undefined without a lane change.
    Tensor right;
    /// The same spread over the width of the body (steps, 7); undefined without a lane change.
    Tensor displayed_right;
};

/// A path of straight segments with a lane width and deviation segments across it.
class Road {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::vector<double> x_, y_, angle_; ///< the start point and heading of every segment
    double width_;                      ///< the width of the lane
    double segment_length_;             ///< the length of a segment
    int64_t deviations_;                ///< the number of deviation segments
    Tensor like_;                       ///< (0), of the dtype and backend of the outputs

  public:
    // Construction --------------------------------------------------------------------------------

    /// A road without a path, which create_path and create_path_along draw.
    Road(double width, double segment_length, int64_t nr_of_deviations);

    /// The road of the start points (N, 2) and headings (N) of its segments.
    Road(double width, double segment_length, int64_t nr_of_deviations, const Tensor &points,
         const Tensor &angles);


    // Basic ---------------------------------------------------------------------------------------

    /// The width of the lane.
    double width() const noexcept { return width_; }

    /// The length of a segment.
    double segment_length() const noexcept { return segment_length_; }

    /// The number of deviation segments.
    int64_t nr_of_deviations() const noexcept { return deviations_; }

    /// The number N of segments.
    int64_t nr_of_segments() const noexcept { return int64_t(x_.size()); }

    /// The start points of the segments (N, 2).
    Tensor points() const;

    /// The headings of the segments (N).
    Tensor angles() const;


    // Operations ----------------------------------------------------------------------------------

    /// The path that starts at `start` (heading, x, y) and turns by delta_angles[i] per segment
    /// for steps[i] segments; the segment length is that of the road unless given.
    Road create_path(const Tensor &start, const std::vector<double> &delta_angles,
                     const std::vector<int64_t> &steps,
                     std::optional<double> segment_length = std::nullopt) const;

    /// The path along the maneuver of the points (x, y), x increasing, in steps of about the
    /// segment length, with a last point 1 m ahead towards the end of the maneuver.
    Road create_path_along(const Tensor &x, const Tensor &y) const;

    /// The probabilities of the deviation segments for `runs` steps of constant driving (D = 8).
    DeviationProbability deviation_probability(int64_t runs) const;

    /// The probabilities of the deviation segments during a lane change (steps, 11), D = 8.
    DeviationProbability deviation_probability(const Tensor &lane_change) const;

    /// The road as data, for display and JSON.
    Record record() const;

    /// The block that operator<< prints.
    std::string display() const;

    /// The probability that a vehicle on this road and one on `other` overlap.
    double intersection_probability(const Road &other, const Tensor &p1, const Tensor &p2,
                                    const Tensor &dev1, const Tensor &dev2,
                                    const IntersectionDatabase &database,
                                    const std::string &type = "car") const;

    /// The middle of the chords of the segments (K, 2); the last segment has none.
    Tensor segment_centers(const std::vector<int64_t> &segments) const;

    /// The centers of the deviation segments of the segments (K * L, 2), segment by segment.
    Tensor segment_centers(const std::vector<int64_t> &segments,
                           const std::vector<int64_t> &deviations) const;

    /// The quadrilateral of a deviation segment as the polytope of its four corners.
    sets::Polytope segment_polytope(int64_t segment, int64_t deviation) const;

    /// The center of a deviation segment (2) and the heading of the segment.
    std::pair<Tensor, double> segment_pose(int64_t segment, int64_t deviation) const;
};

/// Prints the block of the road (display).
std::ostream &operator<<(std::ostream &out, const Road &R);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

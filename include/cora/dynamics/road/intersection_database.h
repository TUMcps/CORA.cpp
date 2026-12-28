// intersection_database - the probability that two vehicles of given relative pose overlap
//
//           p(a, i, j) = |{(u, v) : B_ego(a, i dx, j dy) + u meets B(0, 0) + v}| / 256
//
// B is the body of a vehicle, u and v run over 16 grid points of the two cells in which the
// centers are uncertain. The poses are cut into nr_of_angle_segments angles in [0, pi) and
// nr_of_x_segments x nr_of_y_segments positions of equal width.
//
// Syntax:
//           IntersectionDatabase D = intersection_database(parameters);
//           double p = D.probability(pos1, angle1, pos2, angle2, bicycle);
//
// Inputs:
//           parameters - the sizes of the cells, of the bodies and of the grid
//           pos1 - the position of the first vehicle (2)
//           angle1 - its orientation in radians
//           pos2 - the position of the second vehicle (2)
//           angle2 - its orientation in radians
//           bicycle - whether the other body is a bicycle; default: false, a car
//
// Outputs:
//           D - the tables of a car and of a bicycle, their steps and the radii
//           p - the entry of the relative pose, 0 outside of the table
//
// See also: cora/dynamics/road/road.h
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapter 5.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/intersection/intersectionDatabase.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/intersection_database.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>

namespace cora::dynamics {

/// The sizes from which a database is computed; the defaults are those of the road scenarios.
struct IntersectionParameters {
    /// The length of a segment of the path of the other vehicle [m].
    double segment_length = 4.0;
    /// The width of the lane of its center [m].
    double center_width = 3.5;
    /// The number of lateral deviation segments of that width.
    int64_t deviation_segments = 7;
    /// The length of the cell of the own center [m].
    double ego_segment_length = 1.0;
    /// The width of the cell of the own center [m].
    double ego_segment_width = 0.5;
    /// The length of a car [m].
    double car_length = 4.0;
    /// The width of a car [m].
    double car_width = 2.0;
    /// The length of a bicycle [m].
    double bicycle_length = 2.0;
    /// The width of a bicycle [m].
    double bicycle_width = 0.5;
    /// The number of positions along x.
    int64_t nr_of_x_segments = 44;
    /// The number of positions along y.
    int64_t nr_of_y_segments = 44;
    /// The number of angles in [0, pi).
    int64_t nr_of_angle_segments = 72;
};

/// The tables of the overlap probabilities of a car and of a bicycle with their grid and radii.
struct IntersectionDatabase {
    /// The probabilities with a car (angles, x, y).
    Tensor car;
    /// The probabilities with a bicycle (angles, x, y).
    Tensor bicycle;
    /// The width of an angle segment.
    double angle_step = 0.0;
    /// The width of a segment along x [m].
    double x_step = 0.0;
    /// The width of a segment along y [m].
    double y_step = 0.0;
    /// The radius of the body of a car with the uncertainty of its cell.
    double r_car = 0.0;
    /// The same of a bicycle.
    double r_bicycle = 0.0;
    /// The same of the own vehicle.
    double r_ego = 0.0;
    /// The radius of a car with the uncertainty of the whole lane.
    double r_comb_car = 0.0;
    /// The same of a bicycle.
    double r_comb_bicycle = 0.0;

    /// The entry of the pose of the second vehicle relative to the first, 0 outside of the table.
    double probability(const Tensor &pos1, double angle1, const Tensor &pos2, double angle2,
                       bool bicycle = false) const;
};

/// Computes the tables: every pose against 16 x 16 grid points of the two cells.
IntersectionDatabase intersection_database(const IntersectionParameters &parameters = {});

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

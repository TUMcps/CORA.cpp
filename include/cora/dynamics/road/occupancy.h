// occupancy - probabilistic occupancy of the road: crash probabilities and vehicle interaction
//
//           Theta((x, u), (x', u')) = how likely the follower in cell x picks input u
//
// A rectangle is drawn as the polytope of its vertices. The Markov chains of two vehicles on a road
// are coupled by the interaction matrix of their inputs, and their occupancies give the probability
// of a crash. A state is (position, velocity), an input the acceleration in [-1, 1] as a share of 7
// m/s^2.
//
// Syntax:
//           Tensor p = crash_probability(car1, car2, database, type);
//           bool crash = crash_check(follower, leader, follower_input, leader_input, horizon);
//           Tensor theta = interaction(states, inputs, horizon);
//           Tensor theta = convert_interaction_matrix(blocks);
//           Tensor q = vehicle_body_distribution(old_cells, new_cells, stretch, p);
//
// Inputs:
//           car1 - a vehicle: road, occupancy of its segments and deviations
//           car2 - the second vehicle
//           follower - position [m] and velocity [m/s] of the follower (2)
//           leader - the same of the leader (2)
//           follower_input - its acceleration in [-1, 1]
//           leader_input - the same of the leader
//           horizon - time [s], positive
//           states - the cells of the states of a vehicle, a partition of dimension 2
//           inputs - the cells of its inputs, a partition of dimension 1
//           blocks - the interaction of every pair of inputs (u_f, u_l, x_f, x_l)
//
// Outputs:
//           p - the crash probability of every step (T)
//           crash - whether the follower reaches the leader
//           theta - the interaction matrix (N_f U_f, N_l U_l), a state by its number times U
//           q - the probabilities of the new cells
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
// CORA: discrDynamics/ProbOccupancyPrediction/Car.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <cstdint>
#include <string>

namespace cora::dynamics {

/// A vehicle on a road: the lane of the road has the width of the lane of the vehicle.
struct Car {
    /// The path, the width of the lane and the number of deviation segments.
    Road road;
    /// The probability of every segment (N), or of every step (T, N).
    Tensor position_probability;
    /// The probability of every deviation segment (D).
    Tensor deviation_probability;
};

/// The crash probability of every step (T); a car of one step is held for all.
Tensor crash_probability(const Car &car1, const Car &car2, const IntersectionDatabase &database,
                         const std::string &type = "car");

/// An oriented rectangle, the body of a vehicle.
struct Rectangle {
    /// The extent along the orientation.
    double width;
    /// The extent across it.
    double height;
    /// The orientation in radians.
    double orientation = 0.0;
    /// The center.
    std::array<double, 2> position = {0.0, 0.0};

    /// The four corners (4, 2).
    Tensor vertices() const;

    /// The distance of the corners from the center.
    double radius() const;

    /// Whether the rectangles meet, touching included (separating axes).
    bool is_intersecting(const Rectangle &other) const;
};

/// The points (2, K) turned by theta about the origin.
Tensor rot2d(double theta, const Tensor &points);

/// Whether the follower reaches the leader within the horizon, or, if not, within 100 horizons
/// of full braking of both; it cannot once it stands.
bool crash_check(const Tensor &follower, const Tensor &leader, double follower_input,
                 double leader_input, double horizon);

/// The interaction matrix of a follower and a leader over the cells of states and inputs.
Tensor interaction(const Partition &states, const Partition &inputs, double horizon);

/// The blocks (u_f, u_l, x_f, x_l) as one matrix (x_f u_f, x_l u_l).
Tensor convert_interaction_matrix(const Tensor &blocks);

/// The probabilities of the cells of `old_cells` (N) spread over `new_cells` by a body of the
/// given length; what leaves them is lost.
Tensor vehicle_body_distribution(const Partition &old_cells, const Partition &new_cells,
                                 double stretch, const Tensor &probabilities);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

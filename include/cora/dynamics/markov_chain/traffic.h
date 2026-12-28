// traffic - speed limits, following, crossing and lane changing on a road over a Markov chain
//
//           u(k) is drawn as the free driver does, but no more than the limits l(k) of a state
//
// A vehicle is a Markov chain over cells of position and velocity whose inputs are ordered from
// braking to accelerating. Each mode limits the share of the inputs of every state: the speed
// profile of the road, a vehicle ahead (the interaction matrix), or both lanes and the one behind.
// MarkovChain::simulate takes the limits in MarkovProblem::input_limits, road_crossing and
// lane_change run the coupled chains of their modes.
//
// Syntax:
//           SpeedProfile v = constant_profile(velocity);
//           SpeedProfile v = curve_profile(speed_limit, radius, start, end);
//           SpeedProfile v = brake_profile(initial_speed);
//           Tensor L = speed_restriction(states, inputs, step, profile, options);
//           Tensor L = interaction_limits(interaction, other, steps);
//           MarkovDistributions P = road_crossing(chain, problem, interaction, options);
//           LaneChange C = lane_change(chain, problem, interaction, others, options);
//
// Inputs:
//           velocity - the largest velocity of a road [m/s]
//           speed_limit - the velocity before and after a curve [m/s]
//           radius - the radius of the curve [m]
//           start - the position where the curve starts [m]
//           end - the position where it ends [m]
//           initial_speed - the velocity at the position 0 of a braking road [m/s]
//           states - the cells of position and velocity, dimension 2
//           inputs - the cells of the input, dimension 1
//           step - the duration of a step of the chain [s]
//           profile - the velocity allowed at a position
//           interaction - ((N + 1) m, (N + 1) m), row: the pair of state and input of this vehicle
//           other - the probabilities (N + 1, m) of the other vehicle at the start of every step
//           chain - the chain of the vehicle
//           problem - the start and the limits of MarkovChain::simulate
//           others - the vehicles of both lanes and the one behind
//           options - see CrossingOptions, LaneChangeOptions, SpeedLimitOptions
//
// Outputs:
//           v - the profile
//           L - the largest share of every input in every state (N + 1, m) or (T, N + 1, m)
//           P - the probabilities of the vehicle that yields and then crosses
//           C - the probabilities in both lanes and of the lane change
//
// See also: cora/dynamics/markov_chain/markov_chain.h, cora/dynamics/road/car_model.h
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapter 5.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulate.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulateOptimized.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// The velocity allowed at a position, for a lateral acceleration (its curves).
using SpeedProfile = std::function<double(double position, double acceleration)>;

/// The same velocity everywhere.
SpeedProfile constant_profile(double velocity);

/// speed_limit, and in the curve from start to end the velocity sqrt(a radius) of a lateral
/// acceleration a, with the braking before and the accelerating after it.
SpeedProfile curve_profile(double speed_limit, double radius, double start, double end);

/// The velocity of braking from initial_speed at the position 0: sqrt(v0^2 - 2 a s).
SpeedProfile brake_profile(double initial_speed);

/// The decelerations that speed_restriction assumes for the braking ahead, with their weights.
struct SpeedLimitOptions {
    /// The largest decelerations [m/s^2] that a driver may apply.
    std::vector<double> decelerations = {7.0, 5.0, 3.0, 1.0};
    /// The share of drivers of each deceleration, of the sum 1.
    std::vector<double> weights = {0.05, 0.05, 0.1, 0.8};
    /// The acceleration of a bicycle instead of a car.
    bool bicycle = false;
};

/// The limits (N + 1, m) under which no cell exceeds the profile after a step, mixed over the
/// decelerations; the lowest input is always allowed.
Tensor speed_restriction(const Partition &states, const Partition &inputs, double step,
                         const SpeedProfile &profile, const SpeedLimitOptions &options = {});

/// The limits (steps, N + 1, m) that another vehicle leaves: the interaction matrix applied to its
/// probabilities at the start of every step.
Tensor interaction_limits(const Tensor &interaction, const std::vector<Tensor> &other,
                          int64_t steps);

/// Where a vehicle that crosses another road stops and how often it starts to cross.
struct CrossingOptions {
    /// The position segment (from 0) of the line to cross.
    int64_t segment = 0;
    /// The probability to start crossing in each step, from the segments before the line.
    std::vector<double> probability;
    /// The number of position segments up to the line from which crossing starts.
    int64_t segments_before = 7;
    /// The probabilities of the vehicle on the other road at the start of every step; none: free.
    std::optional<std::vector<Tensor>> other = std::nullopt;
};

/// A vehicle that approaches a road as behind a standing vehicle at the line, and crosses it with
/// the probability of each step: the probabilities of both together.
MarkovDistributions road_crossing(const MarkovChain &chain, const MarkovProblem &problem,
                                  const Tensor &interaction, const CrossingOptions &options);

/// The other vehicles of a lane change, each as the probabilities at the start of every step.
struct LaneChangeTraffic {
    /// The vehicle ahead in the lane of the start.
    std::vector<Tensor> left;
    /// The vehicle ahead in the other lane.
    std::vector<Tensor> right;
    /// The vehicle behind in the other lane.
    std::vector<Tensor> behind;
};

/// The motivation of a lane change and its duration.
struct LaneChangeOptions {
    /// How much each input counts for the motivation from the vehicles ahead (m).
    std::vector<double> front_weights = {0, 1, 2, 3, 4, 4};
    /// The same for the vehicle behind (m).
    std::vector<double> behind_weights = {0, 0, 0, 1, 1, 1};
    /// The tangent of the angle of the motivation: the lane change rate at equal motivations.
    double rate = 0.07;
    /// The duration of a lane change [s].
    double duration = 5.0;
    /// The duration of a step of the chain [s].
    double step = 0.5;
};

/// The probabilities of a vehicle that may change from the left to the right lane.
struct LaneChange {
    /// The probabilities in the lane of the start.
    MarkovDistributions left;
    /// The probabilities in the other lane.
    MarkovDistributions right;
    /// The probability to start a lane change in each step, of the vehicle still in its lane.
    std::vector<double> probability;
    /// Per step (steps, L + 1): still left, then in the first, ..., L-th step of the change.
    Tensor stage;
};

/// The probabilities in both lanes; the share that starts a change in a step takes the free
/// drivers' inputs in the other lane.
LaneChange lane_change(const MarkovChain &chain, const MarkovProblem &problem,
                       const Tensor &interaction, const LaneChangeTraffic &others,
                       const LaneChangeOptions &options = {});

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

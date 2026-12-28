// car_model - the hybrid automaton of a car on a path and the Markov chain that abstracts it
//
//           s' = v,  v' = a(v) u,  u in [-1, 1]
//
// A state is the position along the path and the velocity, the input the share of the largest
// acceleration. The locations are, from 0: accSlow (v' = a_acc u up to change_speed), accFast
// (v' = a_fast v_fast u / v up to limit_speed), sL (the speed limit, v' = 0), dec (v' = a_dec u
// down to standstill) and sS (standstill). car_reach estimates the transitions between the cells
// from runs of a grid of states and inputs, car_reach_reach from reachable sets.
//
// Syntax:
//           CarModel model = init_car(parameters);
//           CarModel model = init_car(CarParameters::bicycle());
//           MarkovChain chain = car_reach(model, points, time_steps);
//           MarkovChain chain = car_reach_reach(model, algorithm);
//           CarAbstraction A = start_car_reach(parameters);
//           CarAbstraction A = start_car_reach_reach(parameters);
//
// Inputs:
//           parameters - the constants of the vehicle and of the cells
//           model - the automaton with the partitions of states and inputs
//           points - grid points of a cell in each dimension, at least 2; optional, default: 5
//           time_steps - the sampled times of a step, at least 1; optional, default: 5
//           algorithm - optional, default: alg::HybridStandard with the step of the model
//
// Outputs:
//           model - the automaton and its cells
//           chain - the transitions of every input; chain.joint(gamma) couples states and inputs
//           A - the chain of a car and the interaction matrix of two of them
//
// See also: cora/dynamics/markov_chain/markov_chain.h, cora/dynamics/road/occupancy.h
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapters 4 and 5.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/initCar.m
// CORA: discrDynamics/ProbOccupancyPrediction/initBicycle.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <cstdint>
#include <optional>

namespace cora::dynamics {

/// The constants of a vehicle and of the cells; the defaults are those of a car.
struct CarParameters {
    /// The length of a cell of the position [m].
    double segment_length = 5.0;
    /// The number of cells of the position.
    int64_t position_segments = 40;
    /// The number of cells of the velocity, from 0 to max_speed.
    int64_t velocity_segments = 10;
    /// The number of cells of the input, from -1 to 1.
    int64_t input_segments = 6;
    /// The largest velocity [m/s].
    double max_speed = 20.0;
    /// The acceleration at low speed [m/s^2].
    double acceleration = 7.0;
    /// The deceleration [m/s^2].
    double deceleration = 7.0;
    /// The acceleration at the speed fast_speed in the location of high speed [m/s^2].
    double fast_acceleration = 7.0;
    /// The speed of fast_acceleration [m/s]; above it the acceleration falls as 1 / v.
    double fast_speed = 7.32;
    /// The velocity at which accSlow ends and accFast starts [m/s].
    double change_speed = 7.3;
    /// The speed limit, at which accFast ends [m/s].
    double limit_speed = 20.0;
    /// The velocity of standstill [m/s].
    double stop_speed = 0.0;
    /// The largest position of the invariants [m].
    double distance = 1e3;
    /// The duration of a step of the chain [s].
    double t_final = 0.5;
    /// The step size of the reachable sets [s].
    double time_step = 0.05;

    /// The constants of a bicycle: slower acceleration, its own speeds.
    static CarParameters bicycle() {
        CarParameters p;
        p.acceleration = 2.5;
        p.fast_acceleration = 2.5;
        p.fast_speed = 2.5;
        p.change_speed = 2.5;
        p.limit_speed = 19.0;
        p.stop_speed = 0.01;
        return p;
    }
};

/// A vehicle as a hybrid automaton with the cells of its states and inputs.
struct CarModel {
    /// The automaton of the five locations accSlow, accFast, sL, dec and sS.
    HybridAutomaton automaton;
    /// The cells of position and velocity.
    Partition states;
    /// The cells of the input.
    Partition inputs;
    /// The constants that the model was built from.
    CarParameters parameters;
};

/// A Markov chain of a car and the interaction matrix of a follower and a leader.
struct CarAbstraction {
    /// The transitions of the car.
    MarkovChain chain;
    /// The interaction matrix of the pairs of state and input.
    Tensor interaction;
};

/// The model of a car; a guard is the hyperplane of a velocity that ends an invariant, so a
/// transition is urgent.
CarModel init_car(const CarParameters &parameters = {});

/// The chain from the runs of a grid of states and inputs in every cell of velocity and input.
MarkovChain car_reach(const CarModel &model, int64_t points = 5, int64_t time_steps = 5);

/// The chain from the reachable sets of every cell of velocity and input.
MarkovChain car_reach_reach(const CarModel &model,
                            const std::optional<alg::HybridReach> &algorithm = std::nullopt);

/// The chain of car_reach of init_car(parameters) with the interaction of two such cars.
CarAbstraction start_car_reach(const CarParameters &parameters = {});

/// The chain of car_reach_reach of init_car(parameters) with the interaction of two such cars.
CarAbstraction start_car_reach_reach(const CarParameters &parameters = {});

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

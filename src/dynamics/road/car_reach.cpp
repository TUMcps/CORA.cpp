// car_reach - the Markov chain of a car from runs of its automaton
//
// Syntax:
//           MarkovChain chain = car_reach(model);
//           MarkovChain chain = car_reach(model, points);
//           MarkovChain chain = car_reach(model, points, time_steps);
//
// Inputs:
//           model - the automaton of a car with its cells
//           points - the grid points of a cell in each dimension; optional, default: 5
//           time_steps - the sampled times of a step; optional, default: 5
//           parameters - the constants of the vehicle and of the cells
//
// Outputs:
//           chain - the transitions of every input
//           A - the chain and the interaction matrix of two cars
//
// See also: cora/dynamics/road/car_model.h
//
// References: none (the model of car_model.h)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/carReach.m
// CORA: discrDynamics/ProbOccupancyPrediction/start_carReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/road/private/priv_car.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// n evenly spaced points of [lo, hi].
std::vector<double> aux_grid(double lo, double hi, int64_t n) {
    std::vector<double> points;
    points.reserve(std::size_t(n));
    for (int64_t k = 0; k < n; ++k) {
        points.push_back(lo + (hi - lo) * double(k) / double(n - 1));
    }
    return points;
}

/// The runs of the grid of a cell of states and one of the inputs: the states (M, 2), the inputs
/// (M, K, 1) and the location each run starts in.
struct Grid {
    std::vector<double> x0, u;
    std::vector<int64_t> starts;
};

Grid aux_runs(const CarModel &model, const CarCell &cell, int64_t points, int64_t K) {
    const std::vector<double> s = aux_grid(cell.lower[0], cell.upper[0], points);
    const std::vector<double> v = aux_grid(cell.lower[1], cell.upper[1], points);
    const std::vector<double> a = aux_grid(cell.u_lower, cell.u_upper, points);
    Grid grid;
    for (const double position : s) {
        for (const double speed : v) {
            for (const double input : a) {
                grid.x0.push_back(position);
                grid.x0.push_back(speed);
                grid.u.insert(grid.u.end(), std::size_t(K), input);
                grid.starts.push_back(priv_start_location(model, speed, input));
            }
        }
    }
    return grid;
}

/// Raises unless the grid and the times are usable.
void aux_check_inputs(int64_t points, int64_t time_steps) {
    if (!(points >= 2 && time_steps >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("need points >= 2 and time_steps >= 1"));
    }
}

/// The states at every sampled time, all runs below each other (M K, 2), and at the end (M, 2).
CORA_FROM_NUMBERS void aux_build(MarkovChain &chain, const CarModel &model, const Grid &grid,
                                 int64_t K, int64_t input, int64_t cell) {
    const int64_t M = int64_t(grid.starts.size());
    const Trajectory runs =
        model.automaton.simulate({.initial_state = Tensor::from_data(grid.x0, {M, 2}),
                                  .start_locations = grid.starts,
                                  .t_final = model.parameters.t_final,
                                  .input = Tensor::from_data(grid.u, {M, K, 1}),
                                  .time_step = model.parameters.t_final / double(K)});
    const Tensor x = runs.x()->squeeze(1);
    chain.build4road(x.slice(1, K, K + 1).reshape({M, 2}), x.slice(1, 1, K + 1).reshape({M * K, 2}),
                     input, cell);
}

} // namespace


// ===========================================  MAIN  =========================================== //

MarkovChain car_reach(const CarModel &model, int64_t points, int64_t time_steps) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(points, time_steps);
    }

    // 1. a chain over the cells of the states
    MarkovChain chain(model.states);
    // 2. every input from the first position cell of every velocity
    for (const CarCell &cell : priv_car_cells(model)) {
        const Grid grid = aux_runs(model, cell, points, time_steps);
        aux_build(chain, model, grid, time_steps, cell.input, cell.state);
    }
    // 3. the chain of the transitions
    return chain;
}

CarAbstraction start_car_reach(const CarParameters &parameters) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_car(parameters);
    }

    // 1. the model and its chain
    const CarModel model = init_car(parameters);
    // 2. with the interaction of two cars
    return {car_reach(model), interaction(model.states, model.inputs, parameters.t_final)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

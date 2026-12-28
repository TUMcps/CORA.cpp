// priv_car - the cells that the abstractions of a car start from
//
// Syntax:
//           std::vector<CarCell> cells = priv_car_cells(model);
//           int64_t location = priv_start_location(model, speed, input);
//
// See also: cora/dynamics/road/car_model.h
//
// References: none (the cells and locations of car_model.h)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/carReach.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/car_model.h"

#include <array>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

/// An input cell and the first position cell of a velocity, with its bounds.
struct CarCell {
    int64_t input, state;
    std::array<double, 2> lower, upper;
    double u_lower, u_upper;
};

/// Every input cell with the first position cell of every velocity, the inputs outermost.
std::vector<CarCell> priv_car_cells(const CarModel &model);

/// Raises unless the constants describe a vehicle.
void priv_check_car(const CarParameters &parameters);

/// The location a vehicle of this speed starts in under this input.
int64_t priv_start_location(const CarModel &model, double speed, double input);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// priv_car - the cells that the abstractions of a car start from
//
// Syntax:
//           std::vector<CarCell> cells = priv_car_cells(model);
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

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/road/private/priv_car.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/global/error.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

/// Raises unless the constants describe a vehicle.
void priv_check_car(const CarParameters &p) {
    // 1. positive constants, at least one cell, ordered speeds
    const bool positive = p.segment_length > 0 && p.max_speed > 0 && p.acceleration > 0 &&
                          p.deceleration > 0 && p.fast_acceleration > 0 && p.fast_speed > 0 &&
                          p.distance > 0 && p.t_final > 0 && p.time_step > 0;
    // 2. the counts
    const bool counts =
        p.position_segments >= 1 && p.velocity_segments >= 1 && p.input_segments >= 1;
    // 3. the speeds
    const bool guards = p.stop_speed >= 0 && p.stop_speed < p.change_speed &&
                        p.change_speed < p.limit_speed && p.limit_speed <= p.max_speed;
    // 4. all hold
    if (!(positive && counts && guards)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the constants of a vehicle are positive, every count at least 1, "
                              "and 0 <= stop_speed < change_speed < limit_speed <= max_speed"));
    }
}

std::vector<CarCell> priv_car_cells(const CarModel &model) {
    // 1. the dividers of the states and inputs
    const std::vector<double> &s = model.states.dividers()[0], &v = model.states.dividers()[1];
    const std::vector<double> &u = model.inputs.dividers()[0];
    // 2. the first position cell of every velocity
    const int64_t positions = model.states.nr_of_segments()[0];
    std::vector<CarCell> cells;
    // 3. one cell of the states per input and velocity
    cells.reserve((u.size() - 1) * (v.size() - 1));
    // 4. the inputs outermost
    for (std::size_t i = 0; i + 1 < u.size(); ++i) {
        for (std::size_t k = 0; k + 1 < v.size(); ++k) {
            cells.push_back({int64_t(i),
                             int64_t(k) * positions,
                             {s[0], v[k]},
                             {s[1], v[k + 1]},
                             u[i],
                             u[i + 1]});
        }
    }
    // 5. result
    return cells;
}

int64_t priv_start_location(const CarModel &model, double speed, double input) {
    // 1. braking or standstill
    const CarParameters &p = model.parameters;
    const int64_t braking = speed > p.stop_speed ? 3 : 4;
    // 2. the location of the speed
    const int64_t driving = speed < p.change_speed ? 0 : speed < p.limit_speed ? 1 : 2;
    // 3. by the sign of the input
    return input > 0 ? driving : braking;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

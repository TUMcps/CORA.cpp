// test_road_init_car - the automaton of a car and of a bicycle
//
//   PROPERTY   runs from random states against the velocity in closed form: the change of the
//              acceleration, the speed limit and standstill
//   HAND       the cells of the default model and of a bicycle
//   ERROR      guards out of order, no cells

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/initCar.m
// CORA: discrDynamics/ProbOccupancyPrediction/initBicycle.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/initCar.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/initBicycle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "car_fixtures.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Random runs of 2 s of the model against the closed form of the velocity.
void aux_runs(const CarModel &model, double v_max, Rng &rng) {
    for (int run = 0; run < 12; ++run) {
        const double v0 = rng.uniform(0.2, v_max), u = rng.uniform(-1.0, 1.0);
        const Trajectory runs = model.automaton.simulate(
            {.initial_state = Tensor::from_data({0.0, v0}, {2}),
             .start_location = u > 0 ? (v0 < model.parameters.change_speed ? 0 : 1) : 3,
             .t_final = 2.0,
             .input = Tensor::from_data({u}, {1}),
             .time_step = 0.5});
        const Tensor x = runs.x()->reshape({5, 2});
        for (int64_t k = 1; k < 5; ++k) {
            const double v = test::car_velocity(model.parameters, v0, u, 0.5 * double(k));
            const double got = x.data()[std::size_t(2 * k + 1)];
            check(std::abs(got - v) < 1e-3, "velocity of the run " + std::to_string(v0) + " " +
                                                std::to_string(u) + " " + std::to_string(k) + " " +
                                                std::to_string(got) + " not " + std::to_string(v));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const CarModel car = init_car();
    check(car.states.nr_of_cells() == 400 && car.inputs.nr_of_cells() == 6, "cells of a car");
    check(car.automaton.locations().size() == 5, "five locations");
    check(car.states.intervals().supremum().data()[0] == 200.0, "200 m");
    Rng rng(7);
    aux_runs(car, 19.0, rng);
    const CarModel bicycle = init_car(CarParameters::bicycle());
    check(bicycle.parameters.limit_speed == 19.0, "the limit of a bicycle");
    aux_runs(bicycle, 18.0, rng);
    CarParameters wrong;
    wrong.change_speed = 25.0;
    check(raises([&] { init_car(wrong); }, Error::wrong_value), "guards out of order");
    wrong = {};
    wrong.input_segments = 0;
    check(raises([&] { init_car(wrong); }, Error::wrong_value), "no cells");
    ChecksScope off(false);
    check(init_car().states.nr_of_cells() == 400, "valid with checks off");
    return test::finish("road init_car");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

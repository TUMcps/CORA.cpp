// init_car - the automaton and the cells of a car or a bicycle
//
// Syntax:
//           CarModel model = init_car();
//           CarModel model = init_car(parameters);
//
// Inputs:
//           parameters - the constants of the vehicle and of the cells; optional, default: a car
//
// Outputs:
//           model - the automaton with the cells of states and inputs
//
// See also: cora/dynamics/road/car_model.h
//
// References: none (the model of car_model.h)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/initCar.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/dynamics/road/car_model.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/road/private/priv_car.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box of positions up to the distance and the velocities [lo, hi].
CORA_FROM_NUMBERS Polytope aux_box(const CarParameters &p, double lo, double hi) {
    return Polytope(
        Interval(Tensor::from_data({0.0, lo}, {2}), Tensor::from_data({p.distance, hi}, {2})));
}

/// A double integrator of the velocity with the gain a (0: the velocity is held).
CORA_FROM_NUMBERS LinearSys aux_integrator(double a) {
    return {Tensor::from_data({0.0, 1.0, 0.0, 0.0}, {2, 2}), Tensor::from_data({0.0, a}, {2, 1})};
}

/// The acceleration at high speed, v' = gain u / v.
NonlinearSys aux_fast(double gain) {
    const InputVectorField f = [gain](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        return std::vector<Expr>{x[1], gain * u[0] / x[1]};
    };
    return {f, 2, 1};
}

/// The hyperplane v = speed.
CORA_FROM_NUMBERS Polytope aux_speed(double speed) {
    return {Tensor::zeros({0, 2}), Tensor::zeros({0}), Tensor::from_data({0.0, 1.0}, {1, 2}),
            Tensor::from_data({speed}, {1})};
}

/// The five locations; the guard of a transition ends the invariant of its location.
CORA_FROM_NUMBERS std::vector<Location> aux_locations(const CarParameters &p) {
    const Tensor keep = Tensor::from_data({1.0, 0.0, 0.0, 0.0}, {2, 2});
    const auto jump = [&](double speed, int64_t target) {
        // the velocity is set to the speed of the guard, so that no rounding leaves the invariant
        const Reset reset = LinearReset(keep, std::nullopt, Tensor::from_data({0.0, speed}, {2}));
        return std::vector<Transition>{{aux_speed(speed), reset, target}};
    };
    std::vector<Location> locations;
    locations.reserve(5);
    locations.emplace_back("accSlow", aux_box(p, 0.0, p.change_speed), jump(p.change_speed, 1),
                           aux_integrator(p.acceleration));
    locations.emplace_back("accFast", aux_box(p, p.change_speed, p.limit_speed),
                           jump(p.limit_speed, 2), aux_fast(p.fast_acceleration * p.fast_speed));
    locations.emplace_back("sL", aux_box(p, 0.0, p.max_speed), std::vector<Transition>{},
                           aux_integrator(0.0));
    locations.emplace_back("dec", aux_box(p, p.stop_speed, p.max_speed), jump(p.stop_speed, 4),
                           aux_integrator(p.deceleration));
    locations.emplace_back("sS", aux_box(p, 0.0, p.max_speed), std::vector<Transition>{},
                           LinearSys(Tensor::zeros({2, 2}), Tensor::zeros({2, 1})));
    return locations;
}

/// The cells of position and velocity.
CORA_FROM_NUMBERS Partition aux_states(const CarParameters &p) {
    const double length = p.segment_length * double(p.position_segments);
    return {Tensor::from_data({0.0, length, 0.0, p.max_speed}, {2, 2}),
            {p.position_segments, p.velocity_segments}};
}

/// The cells of the input.
CORA_FROM_NUMBERS Partition aux_inputs(const CarParameters &p) {
    return {Tensor::from_data({-1.0, 1.0}, {1, 2}), {p.input_segments}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

CarModel init_car(const CarParameters &parameters) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_car(parameters);
    }

    // 1. the cells of position and velocity
    const Partition states = aux_states(parameters);
    // 2. those of the input
    const Partition inputs = aux_inputs(parameters);
    // 3. the automaton
    return {HybridAutomaton("car", aux_locations(parameters)), states, inputs, parameters};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

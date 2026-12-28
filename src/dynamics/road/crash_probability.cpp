// crash_probability - the crash probability of two cars over time
//
// Each step is Road::intersection_probability of the occupancies of that step.
//
// Syntax:
//           Tensor p = crash_probability(car1, car2, database);
//           Tensor p = crash_probability(car1, car2, database, type);
//
// Inputs:
//           car1 - road, position probabilities (N) or (T, N), deviation probabilities (D)
//           car2 - the same of the second car
//           database - the intersection database
//           type - optional, any string that Road::intersection_probability takes, default: "car"
//
// Outputs:
//           p - the probability of every step (T); a car with one step is held for all
//
// See also: cora/dynamics/road/occupancy.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/calculateCrashProbability.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/occupancy.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of steps of a car.
int64_t aux_steps(const Car &car) {
    return car.position_probability.ndim() == 2 ? car.position_probability.size(0) : 1;
}

/// The position probabilities of a step (N); a car of one step keeps them.
Tensor aux_step(const Car &car, int64_t step) {
    const Tensor &p = car.position_probability;
    if (p.ndim() == 1) {
        return p;
    }
    const int64_t at = p.size(0) == 1 ? 0 : step;
    return p.slice(0, at, at + 1).reshape({p.size(1)});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises unless the steps agree or one car has one.
void aux_check_inputs(const Car &car1, const Car &car2) {
    for (const Car *car : {&car1, &car2}) {
        const int64_t rank = car->position_probability.ndim();
        if (rank != 1 && rank != 2) {
            CORA_FAIL(Error::dimension_mismatch, "position probabilities must be (N) or (T, N)");
        }
    }
    const int64_t a = aux_steps(car1), b = aux_steps(car2);
    if (a != b && a != 1 && b != 1) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the cars must have the same number of steps, or one of them one");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor crash_probability(const Car &car1, const Car &car2, const IntersectionDatabase &database,
                         const std::string &type) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(car1, car2);
    }

    // 1. the overlap probability of every step
    const int64_t steps = std::max(aux_steps(car1), aux_steps(car2));
    std::vector<double> p;
    p.reserve(std::size_t(steps));
    // 2. every step in turn
    for (int64_t t = 0; t < steps; ++t) {
        p.push_back(car1.road.intersection_probability(
            car2.road, aux_step(car1, t), aux_step(car2, t), car1.deviation_probability,
            car2.deviation_probability, database, type));
    }
    // 3. as a tensor
    return Tensor::like(car1.position_probability, p, {steps});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

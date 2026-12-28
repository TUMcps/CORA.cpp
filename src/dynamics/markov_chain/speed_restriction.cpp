// speed_restriction - the limits of the inputs that keep a speed profile
//
// Syntax:
//           Tensor L = speed_restriction(states, inputs, step, profile);
//           Tensor L = speed_restriction(states, inputs, step, profile, options);
//
// Inputs:
//           states - the cells of position and velocity, dimension 2
//           inputs - the cells of the input, dimension 1
//           step - the duration of a step of the chain [s]
//           profile - the velocity allowed at a position
//           options - optional, default: {}; decelerations, their weights, a bicycle
//
// Outputs:
//           L - the largest share of every input in every state (N + 1, m)
//
// See also: cora/dynamics/markov_chain/traffic.h
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapter 5.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_speedRestriction.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_speedRestrictionOptimized.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstddef>
#include <numeric>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The acceleration of the input u at the velocity v.
double aux_acceleration(double u, double v, bool bicycle) {
    if (u < 0) {
        return 10 * u;
    }
    const double c4 = bicycle ? 5.0 : 10.0, c5 = bicycle ? 7.0 : 60.0;
    return c4 * (1 - (v / c5) * (v / c5)) * u;
}

/// The number of inputs of a cell (from the lowest) that keep the profile after a step.
std::size_t aux_safe(const std::vector<double> &lower, const std::vector<double> &inputs,
                     double step, const SpeedProfile &profile, double deceleration, bool bicycle) {
    std::size_t crashes = 0;
    for (const double u : inputs) {
        const double a = aux_acceleration(u, lower[1], bicycle), v = a * step + lower[1];
        const double s = 0.5 * a * step * step + lower[1] * step + lower[0];
        crashes += v > 0 && v > profile(s, deceleration) ? 1 : 0;
    }
    return crashes >= inputs.size() ? 1 : inputs.size() - crashes;
}

/// The lower bounds of every cell of a partition.
std::vector<std::vector<double>> aux_lower(const Partition &C) {
    std::vector<std::vector<double>> lower;
    lower.reserve(std::size_t(C.nr_of_cells()));
    for (const auto &box : C.cell_intervals()) {
        lower.push_back(box.infimum().data());
    }
    return lower;
}

/// The limits as numbers, the outside first.
std::vector<double> aux_limits(const Partition &states, const std::vector<double> &inputs,
                               double step, const SpeedProfile &profile,
                               const SpeedLimitOptions &options) {
    const std::vector<std::vector<double>> cells = aux_lower(states);
    const std::size_t m = inputs.size(), n = cells.size() + 1;
    std::vector<double> limits(n * m, 0.0);
    for (std::size_t k = 0; k < options.decelerations.size(); ++k) {
        const double weight = options.weights[k];
        // the outside takes the lowest input
        limits[0] += weight;
        for (std::size_t c = 1; c < n; ++c) {
            const std::size_t safe = aux_safe(cells[c - 1], inputs, step, profile,
                                              options.decelerations[k], options.bicycle);
            for (std::size_t i = 0; i < safe; ++i) {
                limits[c * m + i] += weight;
            }
        }
    }
    return limits;
}

/// Raises unless the partitions, the step and the decelerations fit.
void aux_check_inputs(const Partition &states, const Partition &inputs, double step,
                      const SpeedLimitOptions &options) {
    if (!(states.dim() == 2 && inputs.dim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the states must have dimension 2 and the inputs dimension 1");
    }
    bool valid = step > 0 && !options.decelerations.empty() &&
                 options.weights.size() == options.decelerations.size();
    for (const double w : options.weights) {
        valid = valid && w >= 0;
    }
    for (const double a : options.decelerations) {
        valid = valid && a > 0;
    }
    valid = valid && std::abs(std::accumulate(options.weights.begin(), options.weights.end(), 0.0) -
                              1) <= numerics::kProbabilitySum;
    if (!valid) {
        CORA_FAIL(Error::wrong_value,
                  std::string("need a positive step, positive decelerations and a weight of each, "
                              "of the sum 1"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Tensor speed_restriction(const Partition &states, const Partition &inputs,
                                           double step, const SpeedProfile &profile,
                                           const SpeedLimitOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(states, inputs, step, options);
    }

    // 1. the lowest value of every input cell
    std::vector<double> u;
    u.reserve(std::size_t(inputs.nr_of_cells()));
    // 2. of every cell, in the order of the inputs
    for (const std::vector<double> &lower : aux_lower(inputs)) {
        u.push_back(lower[0]);
    }
    // 3. the limits of every cell
    const std::vector<double> limits = aux_limits(states, u, step, profile, options);
    return Tensor::from_data(limits, {states.nr_of_cells() + 1, inputs.nr_of_cells()});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

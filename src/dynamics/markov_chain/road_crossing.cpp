// road_crossing - a vehicle that yields to a road and then crosses it
//
// Syntax:
//           MarkovDistributions P = road_crossing(chain, problem, interaction, options);
//
// Inputs:
//           chain - the chain of the vehicle over positions and velocities
//           problem - the start, the free driver, the limits and the number of steps
//           interaction - the matrix of the pairs ((N + 1) m, (N + 1) m)
//           options - the line, the probabilities to cross and the other road
//
// Outputs:
//           P - the probabilities of the approaching and the crossing vehicle together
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
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_roadCrossing.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_roadCrossingOptimized.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/markov_chain/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 1 in the pairs of the states that may start to cross, else 0 (N + 1, 1).
CORA_FROM_NUMBERS Tensor aux_filter(const MarkovChain &chain, const CrossingOptions &options) {
    const std::vector<int64_t> segments = chain.field().nr_of_segments();
    std::vector<double> filter(std::size_t(chain.nr_of_states()), 0.0);
    for (int64_t v = 0; v < segments[1]; ++v) {
        for (int64_t s = options.segment - options.segments_before + 1; s <= options.segment; ++s) {
            if (s >= 0) {
                filter[std::size_t(1 + s + v * segments[0])] = 1.0;
            }
        }
    }
    return Tensor::from_data(filter, {chain.nr_of_states(), 1});
}

/// The limits of the vehicle that stands on the line: the interaction with its state, input 0.
CORA_FROM_NUMBERS Tensor aux_standing(const Tensor &interaction, const CrossingOptions &options,
                                      int64_t states, int64_t m) {
    std::vector<double> standing(std::size_t(states * m), 0.0);
    // the cell of the line at the lowest velocity
    standing[std::size_t((options.segment + 1) * m)] = 1.0;
    return interaction.matmul(Tensor::from_data(standing, {states * m, 1})).reshape({states, m});
}

/// Raises unless the chain has positions and velocities and the line is on the road.
void aux_check_inputs(const MarkovChain &chain, const MarkovProblem &problem,
                      const Tensor &interaction, const CrossingOptions &options) {
    priv_check_problem(problem, chain);
    const int64_t pairs = chain.nr_of_states() * chain.nr_of_inputs();
    if (!(chain.field().dim() == 2 && interaction.ndim() == 2 && interaction.size(0) == pairs &&
          interaction.size(1) == pairs)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("needs a chain over positions and velocities and an interaction "
                              "matrix of its pairs of state and input"));
    }
    if (!(options.segment >= 0 && options.segment < chain.field().nr_of_segments()[0] &&
          options.segments_before >= 1 && int64_t(options.probability.size()) >= problem.steps)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("needs a position segment of the line, segments_before >= 1 and a "
                              "probability of every step"));
    }
    for (const double p : options.probability) {
        if (!(p >= 0 && p <= 1)) {
            CORA_FAIL(Error::wrong_value, std::string("the probabilities must lie in [0, 1]"));
        }
    }
}

/// What every step of a crossing uses.
struct Crossing {
    DriveMaps maps;
    /// The states that may start to cross, and the limits of the vehicle that waits.
    Tensor filter, stand;
    /// The limits that the vehicle of the other road leaves, none: free.
    std::optional<Tensor> other;
};

/// The maps of the chain and the limits.
Crossing aux_prepare(const MarkovChain &chain, const MarkovProblem &problem,
                     const Tensor &interaction, const CrossingOptions &options) {
    std::optional<Tensor> other;
    if (options.other) {
        other = interaction_limits(interaction, *options.other, problem.steps);
    }
    return {priv_drive_maps(chain, problem.gamma), aux_filter(chain, options),
            aux_standing(interaction, options, chain.nr_of_states(), chain.nr_of_inputs()), other};
}

/// One step: the approach under the standing vehicle, the crossing under the other road, and the
/// share that starts to cross with the first accelerating input.
void aux_step(const Crossing &c, const MarkovProblem &problem, double probability, int64_t k,
              Tensor &approach, Tensor &cross, MarkovDistributions &P) {
    const Tensor free = priv_free_inputs(problem, approach);
    const std::optional<Tensor> mine = priv_limits(problem, k);
    std::optional<Tensor> crossing = mine;
    if (c.other) {
        const Tensor theirs = c.other->slice(0, k, k + 1).squeeze(0);
        crossing = mine ? mine->minimum(theirs) : theirs;
    }
    const DriveStep waits =
        priv_drive_step(c.maps, approach, free, crossing ? crossing->minimum(c.stand) : c.stand);
    const DriveStep goes = priv_drive_step(c.maps, cross, free, crossing);
    const Tensor leaving = waits.end.multiply(c.filter * probability);
    const int64_t m = approach.size(1);
    approach = waits.end - leaving;
    cross = goes.end + priv_at_input(leaving.sum(1), m / 2, m);
    P.time_interval.push_back(waits.over + goes.over);
    P.time_point.push_back(approach + cross);
}

} // namespace


// ===========================================  MAIN  =========================================== //

MarkovDistributions road_crossing(const MarkovChain &chain, const MarkovProblem &problem,
                                  const Tensor &interaction, const CrossingOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(chain, problem, interaction, options);
    }

    // 1. the maps of the chain and the limits of the two vehicles
    const Crossing crossing = aux_prepare(chain, problem, interaction, options);
    // 2. both vehicles start: approaching with all probability, crossing with none
    Tensor approach =
        problem.initial_probability.expand_dims(1).matmul(problem.initial_inputs.expand_dims(0));
    Tensor cross = approach.zeros_like();
    MarkovDistributions P{{approach}, {}};
    // 3. the steps: the approach stops at the line, a share of it starts to cross
    for (int64_t k = 0; k < problem.steps; ++k) {
        aux_step(crossing, problem, options.probability[std::size_t(k)], k, approach, cross, P);
    }
    // 4. result
    return P;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

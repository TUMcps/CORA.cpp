// lane_change - a vehicle that may change its lane
//
// Syntax:
//           LaneChange C = lane_change(chain, problem, interaction, others);
//           LaneChange C = lane_change(chain, problem, interaction, others, options);
//
// Inputs:
//           chain - the chain of the vehicle
//           problem - the start in the lane, the free driver, the limits and the number of steps
//           interaction - the matrix of the pairs ((N + 1) m, (N + 1) m)
//           others - the vehicles ahead in both lanes and behind in the other
//           options - optional, default: {}; weights, rate and duration of the change
//
// Outputs:
//           C - the probabilities in both lanes, of the change and of its stages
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
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChanging.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbability.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeProbabilityOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_laneChangeEvolution.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivation.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_motivationOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDrivingOptimized.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/markov_chain/traffic.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/markov_chain/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Motivation ----------------------------------------------------------------------------------

/// The weighted inputs that the limits allow, over the states of p (N + 1, m).
double aux_motivation(const std::vector<double> &weights, const Tensor &limits, const Tensor &p) {
    const Tensor mass = p.sum(1).expand_dims(1);
    const std::vector<double> allowed = limits.multiply(mass).sum(0).data();
    return std::inner_product(weights.begin(), weights.end(), allowed.begin(), 0.0);
}

/// The probability to start a lane change from the motivations of the step.
double aux_probability(const Tensor &left, const Tensor &right, const Tensor &interaction,
                       const Tensor &p, const Tensor &behind, const LaneChangeOptions &options) {
    // the vehicle itself, normalized, and what it leaves to the one behind
    const Tensor own = p.divide(p.sum());
    const Tensor leaves =
        interaction.matmul(own.reshape({own.size(0) * own.size(1), 1})).reshape(own.shape());
    const double stay = aux_motivation(options.front_weights, left, own);
    const double go = aux_motivation(options.front_weights, right, own);
    const double free =
        aux_motivation(options.behind_weights, leaves, behind) /
        std::accumulate(options.behind_weights.begin(), options.behind_weights.end(), 0.0);
    if (go * free <= 0) {
        return 0.0;
    }
    return 2 / std::numbers::pi *
           std::atan(std::numbers::pi / 2 * std::tan(options.rate) * go / stay * free);
}

/// The stages of the lane change after one more step, the last one absorbing.
std::vector<double> aux_stage(const std::vector<double> &before, double change) {
    const std::size_t n = before.size();
    std::vector<double> next(n, 0.0);
    next[0] = before[0] * (1 - change);
    next[1] = before[0] * change;
    for (std::size_t i = 1; i + 1 < n; ++i) {
        next[i + 1] += before[i];
    }
    next[n - 1] += before[n - 1];
    return next;
}

/// Raises unless the chain, the matrix and the weights fit.
void aux_check_inputs(const MarkovChain &chain, const MarkovProblem &problem,
                      const LaneChangeTraffic &others, const LaneChangeOptions &options) {
    priv_check_problem(problem, chain);
    const int64_t m = chain.nr_of_inputs();
    if (!(int64_t(options.front_weights.size()) == m &&
          int64_t(options.behind_weights.size()) == m && options.rate > 0 && options.step > 0 &&
          options.duration > 0)) {
        CORA_FAIL(Error::wrong_value,
                  "needs a weight of each of the " + std::to_string(m) +
                      " inputs ahead and behind, and a positive rate, duration and step");
    }
    if (int64_t(others.behind.size()) < problem.steps) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("needs the probabilities of the vehicle behind for every step"));
    }
}


// The Steps ---------------------------------------------------------------------------------------

/// What every step of a lane change uses: the maps of the chain and the limits that the vehicle
/// ahead leaves in either lane.
struct LaneRun {
    DriveMaps maps;
    Tensor left, right;
};

/// The distributions at the start: all in the left lane.
LaneChange aux_start(const MarkovProblem &problem) {
    const Tensor p =
        problem.initial_probability.expand_dims(1).matmul(problem.initial_inputs.expand_dims(0));
    LaneChange C;
    C.left.time_point = {p};
    C.right.time_point = {p.zeros_like()};
    return C;
}

/// One step: the share that changes, then each lane under its own limits.
void aux_step(const LaneRun &run, const MarkovProblem &problem, const Tensor &interaction,
              const LaneChangeTraffic &others, const LaneChangeOptions &options, int64_t k,
              LaneChange &C) {
    const Tensor left = C.left.time_point.back();
    const Tensor free = priv_free_inputs(problem, left);
    const std::optional<Tensor> mine = priv_limits(problem, k);
    const Tensor A = run.left.slice(0, k, k + 1).squeeze(0);
    const Tensor B = run.right.slice(0, k, k + 1).squeeze(0);
    const double change =
        aux_probability(A, B, interaction, left, others.behind[std::size_t(k)], options);
    // the share that changes takes the inputs of the free driver in the other lane
    const Tensor moving = left.sum(1).expand_dims(1).matmul(free.expand_dims(0)) * change;
    const DriveStep a =
        priv_drive_step(run.maps, left * (1 - change), free, mine ? mine->minimum(A) : A);
    const DriveStep b = priv_drive_step(run.maps, C.right.time_point.back() + moving, free,
                                        mine ? mine->minimum(B) : B);
    C.left.time_interval.push_back(a.over);
    C.right.time_interval.push_back(b.over);
    C.left.time_point.push_back(a.end);
    C.right.time_point.push_back(b.end);
    C.probability.push_back(change);
}

/// The stages after every step (steps, parts), from all in the first one.
CORA_FROM_NUMBERS Tensor aux_stages(const std::vector<double> &probability,
                                    const LaneChangeOptions &options) {
    std::vector<double> stage(std::size_t(std::ceil(options.duration / options.step)) + 1, 0.0);
    stage[0] = 1.0;
    std::vector<double> stages;
    for (const double change : probability) {
        stage = aux_stage(stage, change);
        stages.insert(stages.end(), stage.begin(), stage.end());
    }
    return Tensor::from_data(stages, {int64_t(probability.size()), int64_t(stage.size())});
}

} // namespace


// ===========================================  MAIN  =========================================== //

LaneChange lane_change(const MarkovChain &chain, const MarkovProblem &problem,
                       const Tensor &interaction, const LaneChangeTraffic &others,
                       const LaneChangeOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(chain, problem, others, options);
    }

    // 1. the maps of the chain and the limits that the vehicles ahead leave
    const LaneRun run{priv_drive_maps(chain, problem.gamma),
                      interaction_limits(interaction, others.left, problem.steps),
                      interaction_limits(interaction, others.right, problem.steps)};
    // 2. the start: all in the left lane
    LaneChange C = aux_start(problem);
    // 3. the steps
    for (int64_t k = 0; k < problem.steps; ++k) {
        aux_step(run, problem, interaction, others, options, k, C);
    }
    // 4. the stages of the change
    C.stage = aux_stages(C.probability, options);
    return C;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

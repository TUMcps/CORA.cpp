// simulate - the probabilities of the states and inputs of a Markov chain over time
//
// In every step the states change by the matrix of their input. Then the input of every state
// changes: input i follows j with the weight l_i / ((i - j)^2 + gamma), where l is the distribution
// free_inputs cut to the limits of the state, and what is cut goes to the next lower input. Order
// the inputs from the one that is always allowed, such as braking, upwards.
//
// Syntax:
//           MarkovDistributions P = chain.simulate(problem);
//
// Inputs:
//           chain - a Markov chain of N cells and m inputs
//           problem - the problem:
//             initial_probability - the probability of the states at the start (N + 1)
//             initial_inputs - that of the inputs in the first step (m)
//             free_inputs - the distribution of the inputs aimed at (m); default: uniform
//             input_limits - the largest shares (N + 1, m) or (steps, N + 1, m); default: 1
//             gamma - how freely the inputs change, positive; default: 0.2
//             steps - the number of steps, at least 1
//
// Outputs:
//           P.time_point - the probabilities (N + 1, m) at the start and at the end of every step
//           P.time_interval - the mean over every step (N + 1, m)
//
// See also: joint, marginal, mean_along, follow
//
// References:
//    [1] M. Althoff. "Reachability analysis and its application to the safety assessment of
//        autonomous cars", Dissertation, TU Muenchen, 2010, chapters 4 and 5.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/simulation.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/get.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/set.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_driving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_drivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_singleStepDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDriving.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_freeDrivingOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combine.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_combineOptimized.m
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_normalize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/markov_chain/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The matrices of an input.
struct Steps {
    SparseMatrix T, OT;
    std::vector<char> known; ///< whether the state has transitions
};

/// The matrices of all inputs.
std::vector<Steps> aux_maps(const MarkovChain &chain) {
    std::vector<Steps> maps;
    for (int64_t u = 0; u < chain.nr_of_inputs(); ++u) {
        maps.push_back(
            {chain.T(u), chain.OT(u), std::vector<char>(std::size_t(chain.nr_of_states()))});
        for (const int64_t j : maps.back().T.columns()) {
            maps.back().known[std::size_t(j)] = 1;
        }
    }
    return maps;
}

/// The matrix of its input applied to every column of p, over the step or at its end.
Tensor aux_apply(const std::vector<Steps> &maps, const Tensor &p, bool over) {
    const std::vector<double> flat = p.matrix_transpose().data();
    const auto states = std::size_t(p.size(0));
    std::vector<double> out(flat.size());
    for (std::size_t u = 0; u < maps.size(); ++u) {
        (over ? maps[u].OT : maps[u].T).matvec(&flat[u * states], &out[u * states]);
    }
    return Tensor::like(p, out, {p.size(1), p.size(0)}).matrix_transpose();
}

/// The shares of the inputs in every state in step k: free_inputs, cut from the highest input on to
/// the limits, the rest given to the next lower one.
Tensor aux_shares(const MarkovProblem &problem, int64_t k, const Tensor &like) {
    const Tensor free =
        problem.free_inputs
            ? *problem.free_inputs
            : problem.initial_inputs.full_like({like.size(1)}, 1.0 / double(like.size(1)));
    Tensor limits = like.full_like(like.shape(), 1.0);
    if (problem.input_limits) {
        const Tensor &L = *problem.input_limits;
        limits = L.ndim() == 3 ? L.slice(0, k, k + 1).squeeze(0) : L;
    }
    const std::vector<double> f = free.data(), l = limits.data();
    std::vector<double> shares(l.size());
    const std::size_t m = f.size();
    for (std::size_t s = 0; s < l.size() / m; ++s) {
        double rest = 0;
        for (std::size_t u = m; u-- > 0;) {
            const double wanted = f[u] + rest;
            shares[s * m + u] = std::min(wanted, l[s * m + u]);
            rest = wanted - shares[s * m + u];
        }
    }
    return Tensor::like(like, shares, like.shape());
}

/// The inputs of every state changed: p_i becomes the sum over j of
/// shares_i change_ij / (sum over l of shares_l change_lj) p_j.
Tensor aux_change_inputs(const Tensor &p, const Tensor &shares, const Tensor &change) {
    // the sum of the column j in every state
    const Tensor sums = shares.matmul(change);
    const Tensor zero = p.zeros_like();
    if (p.greater(zero).multiply(sums.less_equal(zero)).max().item() > 0) {
        CORA_FAIL(Error::wrong_value,
                  std::string("input_limits leave no input in a state that is reached"));
    }
    const Tensor scaled = p.divide(sums.maximum(numerics::kTiny));
    return shares.multiply(scaled.matmul(change.matrix_transpose()));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if a state with a probability has no transitions for its input.
void aux_check_known(const Tensor &p, const std::vector<Steps> &maps) {
    const std::vector<double> flat = p.data();
    for (std::size_t k = 0; k < flat.size(); ++k) {
        const std::size_t state = k / maps.size(), input = k % maps.size();
        if (flat[k] > 0 && maps[input].known[state] == 0) {
            CORA_FAIL(Error::wrong_value, "the cell " + std::to_string(int64_t(state) - 1) +
                                              " has no transitions for the input " +
                                              std::to_string(input));
        }
    }
}

/// Whether p is a vector (n) of probabilities.
bool aux_is_probability(const Tensor &p, int64_t n) {
    return p.defined() && p.ndim() == 1 && p.size(0) == n && p.min().item() >= 0 &&
           std::abs(p.sum().item() - 1) <= numerics::kProbabilitySum;
}

/// Raises unless the limits are shares of every state and input.
void aux_check_limits(const Tensor &L, int64_t steps, int64_t states, int64_t m) {
    const int first = int(L.ndim()) - 2;
    if (!((L.ndim() == 2 || (L.ndim() == 3 && L.size(0) == steps)) && L.size(first) == states &&
          L.size(first + 1) == m && L.min().item() >= 0)) {
        CORA_FAIL(Error::dimension_mismatch, "input_limits must be shares (states, inputs) = (" +
                                                 std::to_string(states) + ", " + std::to_string(m) +
                                                 "), for all steps or for each");
    }
}

/// Raises if the inputs of MarkovChain::simulate are wrong.
void aux_check_inputs(const MarkovProblem &problem, int64_t states, int64_t m) {
    if (!(aux_is_probability(problem.initial_probability, states) &&
          aux_is_probability(problem.initial_inputs, m) &&
          (!problem.free_inputs || aux_is_probability(*problem.free_inputs, m)))) {
        CORA_FAIL(Error::wrong_value, "needs probabilities of the " + std::to_string(states) +
                                          " states and the " + std::to_string(m) +
                                          " inputs, of the sum 1");
    }
    if (!(std::isfinite(problem.gamma) && problem.gamma > 0 && problem.steps >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("gamma must be positive and there must be a step"));
    }
    if (problem.input_limits) {
        aux_check_limits(*problem.input_limits, problem.steps, states, m);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

MarkovDistributions MarkovChain::simulate(const MarkovProblem &problem) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, nr_of_states(), nr_of_inputs());
    }

    // 1. the matrices of the inputs and the weights of their change
    const std::vector<Steps> maps = aux_maps(*this);
    const Tensor change = priv_input_change(nr_of_inputs(), problem.gamma);
    // 2. the start: every state with the same distribution of the inputs
    MarkovDistributions P;
    P.time_point.push_back(
        problem.initial_probability.expand_dims(1).matmul(problem.initial_inputs.expand_dims(0)));
    // 3. the steps of the states, then of the inputs
    for (int64_t k = 0; k < problem.steps; ++k) {
        const Tensor p = P.time_point.back(), shares = aux_shares(problem, k, p);
        aux_check_known(p, maps);
        P.time_interval.push_back(aux_apply(maps, p, true));
        P.time_point.push_back(aux_change_inputs(aux_apply(maps, p, false), shares, change));
    }
    // 4. result
    return P;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

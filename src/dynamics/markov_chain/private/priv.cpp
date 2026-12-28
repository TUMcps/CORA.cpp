// priv - how the inputs of a Markov chain change, and the columns of a road
//
// The inputs are ordered, so that a close one is a more likely successor: input i follows j with
// the weight 1 / ((i - j)^2 + gamma). For gamma to 0 the input is held, a large gamma forgets it.
//
// Syntax:
//           Tensor G = priv_input_change(m, gamma);
//           priv_check_road(field, cell);
//
// Inputs:
//           m - the number of inputs
//           gamma - how freely the inputs change, positive
//
// Outputs:
//           G - column j: the probability of the inputs that follow the input j (m, m)
//
// See also: MarkovChain::joint, MarkovChain::simulate

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: discrDynamics/ProbOccupancyPrediction/@simulation/private/priv_gammaMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/markov_chain/private/priv.h"
#include "cora/dynamics/markov_chain/markov_chain.h"
#include "cora/dynamics/partition/partition.h"
#include "cora/global/error.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Roads ---------------------------------------------------------------------------------------

/// A column moved `shift` segments along the positions; what passes the end is added to outside.
std::vector<std::pair<int64_t, double>>
aux_shift(const std::vector<std::pair<int64_t, double>> &column, int64_t shift, int64_t positions) {
    std::map<int64_t, double> moved;
    for (const auto &[state, p] : column) {
        const bool stays = state > 0 && (state - 1) % positions + shift < positions;
        moved[stays ? state + shift : 0] += p;
    }
    return {moved.begin(), moved.end()};
}

/// Whether the dividers of the first dimension are evenly spaced.
bool aux_even(const Partition &field) {
    const std::vector<double> &d = field.dividers().front();
    const double width = d[1] - d[0];
    bool even = true;
    for (std::size_t k = 1; k + 1 < d.size(); ++k) {
        even = even && std::abs(d[k + 1] - d[k] - width) <= numerics::kStepCount * width;
    }
    return even;
}


// The Driving Step --------------------------------------------------------------------------------

/// The matrices of the inputs applied to the columns of p (N + 1, m).
Tensor aux_apply(const std::vector<SparseMatrix> &maps, const Tensor &p) {
    const std::vector<double> flat = p.matrix_transpose().data();
    const auto states = std::size_t(p.size(0));
    std::vector<double> out(flat.size());
    for (std::size_t u = 0; u < maps.size(); ++u) {
        maps[u].matvec(&flat[u * states], &out[u * states]);
    }
    return Tensor::like(p, out, {p.size(1), p.size(0)}).matrix_transpose();
}

/// The share of every input in every state: the free driver's, what a limit refuses moves to the
/// next lower input.
Tensor aux_shares(const Tensor &free, const std::optional<Tensor> &limits, const Tensor &like) {
    const Tensor L = limits ? *limits : like.full_like(like.shape(), 1.0);
    const std::vector<double> f = free.data(), l = L.data();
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

/// The inputs of p (N + 1, m) changed by `change` within the shares of every state.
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

/// Raises if a pair that is reached has no transitions.
void aux_check_known(const Tensor &p, const std::vector<std::vector<char>> &known) {
    const std::vector<double> flat = p.data();
    for (std::size_t k = 0; k < flat.size(); ++k) {
        const std::size_t state = k / known.size(), input = k % known.size();
        if (flat[k] > 0 && known[input][state] == 0) {
            CORA_FAIL(Error::wrong_value, "the cell " + std::to_string(int64_t(state) - 1) +
                                              " has no transitions for the input " +
                                              std::to_string(input));
        }
    }
}

/// Whether p is a vector (n) of probabilities.
/// Whether p is a probability of n entries.
bool aux_is_probability(const Tensor &p, int64_t n) {
    return p.defined() && p.ndim() == 1 && p.size(0) == n && p.min().item() >= 0 &&
           std::abs(p.sum().item() - 1) <= numerics::kProbabilitySum;
}

/// Raises unless the limits are shares of every state and input.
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
/// Raises unless the problem fits a chain of these sizes.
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

CORA_FROM_NUMBERS Tensor priv_input_change(int64_t m, double gamma) {
    // 1. the weights
    std::vector<double> weights;
    weights.reserve(std::size_t(m * m));
    // 2. of every pair of inputs
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < m; ++j) {
            weights.push_back(1.0 / (double((i - j) * (i - j)) + gamma));
        }
    }
    // 3. the columns normalized
    const Tensor W = Tensor::from_data(weights, {m, m});
    return W.divide(W.sum(0));
}

void priv_check_road(const Partition &field, int64_t cell) {
    // 1. segments of one width
    if (!aux_even(field)) {
        CORA_FAIL(Error::not_supported,
                  std::string("the columns are shifted along the positions, so the segments of the "
                              "first dimension must have one width"));
    }
    // 2. a cell of the first position
    const int64_t positions = field.nr_of_segments().front();
    // 3. in range and in the first segment
    if (cell < 0 || cell >= field.nr_of_cells() || cell % positions != 0) {
        CORA_FAIL(Error::out_of_domain,
                  "the cell must be in the first segment of the first dimension, a multiple of " +
                      std::to_string(positions));
    }
}

void MarkovChain::copy_along_road(int64_t input, int64_t cell) {
    // 1. both matrices of the input
    const int64_t positions = field_.nr_of_segments().front();
    Transitions &columns = transitions(input);
    // 2. the column of the cell, shifted to every other position
    for (std::vector<Column> *matrix : {&columns.T, &columns.OT}) {
        const Column first = (*matrix)[std::size_t(cell) + 1];
        for (int64_t shift = 1; shift < positions; ++shift) {
            (*matrix)[std::size_t(cell + shift) + 1] = aux_shift(first, shift, positions);
        }
    }
}

DriveMaps priv_drive_maps(const MarkovChain &chain, double gamma) {
    // 1. the matrices of every input and the states that have transitions
    DriveMaps maps;
    // 2. for every input
    for (int64_t u = 0; u < chain.nr_of_inputs(); ++u) {
        maps.T.push_back(chain.T(u));
        maps.OT.push_back(chain.OT(u));
        maps.known.emplace_back(std::size_t(chain.nr_of_states()));
        for (const int64_t j : maps.T.back().columns()) {
            maps.known.back()[std::size_t(j)] = 1;
        }
    }
    // 3. the weights of the change of the inputs
    maps.change = priv_input_change(chain.nr_of_inputs(), gamma);
    return maps;
}

DriveStep priv_drive_step(const DriveMaps &maps, const Tensor &p, const Tensor &free,
                          const std::optional<Tensor> &limits) {
    // 1. every reached pair has transitions
    aux_check_known(p, maps.known);
    // 2. the states move
    const Tensor end = aux_apply(maps.T, p);
    // 3. then the inputs change
    return {aux_apply(maps.OT, p),
            aux_change_inputs(end, aux_shares(free, limits, p), maps.change)};
}

Tensor priv_free_inputs(const MarkovProblem &problem, const Tensor &p) {
    // 1. those given, else all alike
    return problem.free_inputs
               ? *problem.free_inputs
               : problem.initial_inputs.full_like({p.size(1)}, 1.0 / double(p.size(1)));
}

std::optional<Tensor> priv_limits(const MarkovProblem &problem, int64_t k) {
    // 1. none
    const std::optional<Tensor> &L = problem.input_limits;
    // 2. one for all steps, or that of the step
    return !L || L->ndim() != 3 ? L : std::optional<Tensor>(L->slice(0, k, k + 1).squeeze(0));
}

CORA_FROM_NUMBERS Tensor priv_at_input(const Tensor &mass, int64_t input, int64_t m) {
    // 1. the unit row of the input
    std::vector<double> unit(std::size_t(m), 0.0);
    unit[std::size_t(input)] = 1.0;
    // 2. the mass in its column
    return mass.expand_dims(1).matmul(Tensor::like(mass, unit, {1, m}));
}

void priv_check_problem(const MarkovProblem &problem, const MarkovChain &chain) {
    // 1. the problem by the sizes of the chain
    aux_check_inputs(problem, chain.nr_of_states(), chain.nr_of_inputs());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

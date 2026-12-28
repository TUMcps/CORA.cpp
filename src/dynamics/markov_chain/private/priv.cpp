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
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

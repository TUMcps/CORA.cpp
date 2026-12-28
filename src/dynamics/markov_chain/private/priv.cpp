// priv - how the inputs of a Markov chain change
//
// The inputs are ordered, so that a close one is a more likely successor: input i follows j with
// the weight 1 / ((i - j)^2 + gamma). For gamma to 0 the input is held, a large gamma forgets it.
//
// Syntax:
//           Tensor G = priv_input_change(m, gamma);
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
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {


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

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

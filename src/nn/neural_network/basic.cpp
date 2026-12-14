// basic - the small functions of NeuralNetwork: accessors and shape queries
//
// See also: neural_network

// CORA authors: Tobias Ladner
// CORA: nn/@neuralNetwork/getNumNeurons.m
// CORA: nn/@neuralNetwork/getNumParams.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

// ========================================  is_dense  ======================================== //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// Whether every layer is a matrix (the set operations other than verify need that).
bool NeuralNetwork::is_dense() const {
    for (const Layer &layer : pairs_.layers) {
        if (layer.plan) {
            return false;
        }
    }
    return true;
}


// ========================================  is_chain  ======================================== //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// Whether every layer reads the layer before only (the set operations other than verify and the
/// points need that).
bool NeuralNetwork::is_chain() const {
    for (std::size_t k = 0; k < pairs_.layers.size(); ++k) {
        if (pairs_.layers[k].source != int64_t(k) - 1 || !pairs_.layers[k].residuals.empty()) {
            return false;
        }
    }
    return true;
}


// =========================================  source  ========================================= //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// The output layer k reads: the index of a layer, -1 for the network's input.
int64_t NeuralNetwork::source(std::size_t k) const { return pairs_.layers[k].source; }


// =======================================  num_neurons  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

/// The number of neurons in front of each layer and after the last, (num_layers + 1) entries.
std::vector<int64_t> NeuralNetwork::num_neurons() const {
    std::vector<int64_t> n;
    n.reserve(pairs_.layers.size() + 1);
    for (const Layer &layer : pairs_.layers) {
        n.push_back(layer.inputs());
    }
    n.push_back(pairs_.layers.back().outputs());
    return n;
}


// =======================================  num_params  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

/// The learnable parameters of a dense network: the entries of all W and b.
int64_t NeuralNetwork::num_params() const {
    if (!is_dense()) {
        CORA_FAIL(Error::not_supported, std::string("only dense layers keep their parameters"));
    }
    return std::accumulate(
        pairs_.layers.begin(), pairs_.layers.end(), int64_t(0),
        [](int64_t sum, const Layer &l) { return sum + l.W.numel() + l.b.numel(); });
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

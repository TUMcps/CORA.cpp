// basic - the small functions of NeuralNetwork: accessors and shape queries
//
// See also: neural_network

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"
#include "global/format.h"

#include <memory>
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
    for (const Layer &layer : layers_) {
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
    for (std::size_t k = 0; k < layers_.size(); ++k) {
        if (layers_[k].source != int64_t(k) - 1 || !layers_[k].residuals.empty()) {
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
int64_t NeuralNetwork::source(std::size_t k) const { return layers_[k].source; }

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

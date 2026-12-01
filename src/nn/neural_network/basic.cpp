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

namespace cora {


// ===========================================  MAIN  =========================================== //

// ========================================  is_dense  ======================================== //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

bool NeuralNetwork::is_dense() const {
    for (const Layer &layer : layers_)
        if (layer.plan) return false;
    return true;
}


// ========================================  is_chain  ======================================== //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

bool NeuralNetwork::is_chain() const {
    for (std::size_t k = 0; k < layers_.size(); ++k)
        if (layers_[k].source != int64_t(k) - 1 || !layers_[k].residuals.empty()) return false;
    return true;
}


// =========================================  source  ========================================= //
// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

int64_t NeuralNetwork::source(std::size_t k) const { return layers_[k].source; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

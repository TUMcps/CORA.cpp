// priv_values - the values of a network at rows, with the graph
//
// The network evaluated at the rows (B, n) as torch tensors: the losses and the attacks.
//
// See also: priv_values.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the losses, shared by their files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/rl/losses/private/priv_values.h"
#include "cora/nn/neural_network/neural_network.h"

#include "cora/global/backend/torch.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

/// The values of a network at the rows x, with the graph.
torch::Tensor priv_values(const NeuralNetwork &net, const torch::Tensor &x) {
    return to_torch(net.evaluate(from_torch(x)));
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// evaluate_set - the output sets of a network over a batch of zonotopes
//
// The batch propagation of the zonotopes (B, n), (B, q, n) with the options of an agent's set
// propagation: the lines over the neurons' bounds, the errors as generators, and the custom
// backward pass or autograd through the lines held fixed.
//
// Syntax:
//           SetValue Y = evaluate_set(net, c, G, propagation);
//
// Inputs:
//           net - a dense chain
//           c - the centers (B, n)
//           G - the generators (B, q, n)
//           propagation - SetPropagation
//
// Outputs:
//           Y - the centers (B, m) and generators (B, q + errors, m)
//
// See also: critic_loss, actor_loss, cora/nn/rl/losses.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA calls the network's evaluateZonotopeBatch in place with its options

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/set_propagation.h"

#include "cora/global/backend/torch.h"
#include "cora/nn/train/custom_backward.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

SetValue evaluate_set(const NeuralNetwork &net, const torch::Tensor &c, const torch::Tensor &G,
                      const SetPropagation &propagation) {
    // 1. the options of the propagation
    ZonotopeBatchOptions options;
    // 2. the number of approximation errors
    options.num_approx_err = propagation.num_approx_err;
    // 3. the polynomial method
    options.poly_method = propagation.poly_method;
    // 4. the order of the approximation error
    options.approx_error_order = propagation.approx_error_order;
    // 5. autograd holds the lines (detached) without exact_backprop, as the custom pass does
    options.hold_lines = !propagation.exact_backprop;
    // 6. the set evaluation
    const ZonotopeBatch Y =
        propagation.custom_backward
            ? evaluate_zonotope_batch_custom(net, from_torch(c), from_torch(G), options,
                                             propagation.exact_backprop)
            : net.evaluate_zonotope_batch(from_torch(c), from_torch(G), options);
    // 7. the center and the generators
    return {to_torch(Y.c), to_torch(Y.G)};
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

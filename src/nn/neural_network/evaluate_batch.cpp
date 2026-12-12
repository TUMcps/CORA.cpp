// evaluate_batch - a batch of zonotopes through the network
//
// B zonotopes (centers (B, n), generators (B, q, n)) go through the layers together, each
// activation by its line over the neuron's bounds (poly_method "bounds" or "singh"), the errors in
// generators of their own (the first num_approx_err of each layer, in the approx_error_order; the
// others in the radius dr of the interval center). The propagation is that of verify
// (priv_zono_batch.cpp). Raises Error::dimension_mismatch if the centers and generators are not (B,
// n) and (B, q, n) of the network's n.
//
// Syntax:
//           evaluate_batch() - the member of NeuralNetwork, e.g.
//           ZonotopeBatch Y = nn.evaluate_zonotope_batch(c, G);
//
// Inputs:
//           nn - the network
//           c - the centers of the zonotopes (B, n)
//           G - the generators of the zonotopes (B, q, n)
//           options - the ZonotopeBatchOptions (default ZonotopeBatchOptions())
//
// Outputs:
//           Y - the output zonotopes: centers c (B, m), generators G (B, q + errors, m) and radius
//             dr (B, m) of the interval center
//
// See also: cora/nn/neural_network/neural_network.h, priv_zono_batch.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/evaluateZonotopeBatch.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <cmath>
#include <string>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::evaluate_zonotope_batch are wrong.
void aux_check_inputs(const NeuralNetwork &self, const Tensor &c, const Tensor &G) {
    if (!(c.ndim() == 2 && G.ndim() == 3 && c.shape()[1] == self.input_dim() &&
          G.shape()[0] == c.shape()[0] && G.shape()[2] == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "evaluate_zonotope_batch: the centers are (B, " +
                      std::to_string(self.input_dim()) + ") and the generators (B, q, " +
                      std::to_string(self.input_dim()) + "), got " + shape_text(c.shape()) +
                      " and " + shape_text(G.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonotopeBatch NeuralNetwork::evaluate_zonotope_batch(const Tensor &c, const Tensor &G,
                                                     const ZonotopeBatchOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, c, G);
    }

    // 1. the network on the batch
    const ZonoNet zono = priv_batch_net(*this, G.shape()[1], options);
    // 2. the forward pass
    const ZonoPropagation out = zono.forward(c, Tensor(), G, Tensor(), nullptr, false);
    // 3. the image of the batch
    return {out.c, out.G, out.dr};
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

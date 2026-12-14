// inv_sqrt_root - the inverse square root of positive inputs, an activation layer of a network
//
//           y = x^(-1/2)  (x > 0)
//
// An activation of a network's list (layer.h): the inverse square root of positive inputs of every
// neuron. It takes its size from the layer before; at the start of a network the size is its
// argument. After a linear layer it is the activation of that layer's pair, anywhere else it gets
// the identity map. A set is enclosed neuron by neuron by a line and an error.
//
// Syntax:
//           L = InvSqrtRoot();
//           L = InvSqrtRoot(size);
//
// Inputs:
//           size - the number of inputs; optional, default: those of the layer before (-1)
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnInvSqrtRootLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/nonlinear/inv_sqrt_root.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/activation.h"

#include <cstdint>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

InvSqrtRoot::InvSqrtRoot(int64_t size)
    : AnyLayer(Activation::inv_sqrt_root, "inv_sqrt_root", size) {}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// root - the square root of non-negative inputs, an activation layer of a neural network
//
//           y = sqrt x  (x >= 0)
//
// An activation of a network's list (layer.h): the square root of non-negative inputs of every
// neuron. It takes its size from the layer before; at the start of a network the size is its
// argument. After a linear layer it is the activation of that layer's pair, anywhere else it gets
// the identity map. A set is enclosed neuron by neuron by a line and an error.
//
// Syntax:
//           L = Root();
//           L = Root(size);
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
// CORA: nn/layers/nonlinear/nnRootLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/nonlinear/root.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/activation.h"

#include <cstdint>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

Root::Root(int64_t size) : AnyLayer(Activation::root, "root", size) {}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

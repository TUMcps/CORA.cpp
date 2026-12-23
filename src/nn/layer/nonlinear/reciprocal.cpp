// reciprocal - the reciprocal of the sums of a softmax, an activation layer of a neural network
//
//           y = 1 / max(x, 1)
//
// An activation of a network's list (layer.h): the reciprocal of the sums of a softmax of every
// neuron. It takes its size from the layer before; at the start of a network the size is its
// argument. After a linear layer it is the activation of that layer's pair, anywhere else it gets
// the identity map. The last step of Softmax, whose sums are at least 1; a set is enclosed neuron
// by neuron.
//
// Syntax:
//           L = Reciprocal();
//           L = Reciprocal(size);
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
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the step of this port's softmax has no CORA layer
// CORA.cpp: coracpp/neuralNetwork/reciprocal_layer

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/layer/layer.h"

#include <cstdint>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

Reciprocal::Reciprocal(int64_t size) : AnyLayer(Activation::reciprocal, "reciprocal", size) {}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

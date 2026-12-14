// relu - the rectified linear unit, an activation layer of a neural network
//
//           y = max(x, 0)
//
// An activation of a network's list (layer.h): the rectified linear unit of every neuron. It takes
// its size from the layer before; at the start of a network the size is its argument. After a
// linear layer it is the activation of that layer's pair, anywhere else it gets the identity map. A
// set is enclosed neuron by neuron by the tightest parallelogram of each unstable neuron.
//
// Syntax:
//           L = ReLU();
//           L = ReLU(size);
//
// Inputs:
//           size - the number of inputs; optional, default: those of the layer before (-1)
//
// Outputs:
//           L - the layer, an entry of a network's list
//
// See also: layer.h, cora/nn/neural_network/neural_network.h
//
// References: none (the enclosure of the activation stands in evaluate.cpp)

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nonlinear/nnReLULayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/activation.h"

#include <cstdint>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

ReLU::ReLU(int64_t size) : AnyLayer(Activation::relu, "relu", size) {}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

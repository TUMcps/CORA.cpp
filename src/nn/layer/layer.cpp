// layer - the constructors of AnyLayer, an entry of a network's list of layers
//
// An entry is a linear layer (a Layer: Linear, Conv2d, Gather, ...) named by its class, the short
// form (W, b) of Linear(W, b), or, through the classes of the activations and of the layers of
// several steps (ReLU, Softmax, Composite, ...), an activation on a number of values. Raises
// Error::wrong_input_in_constructor if the size of an activation is neither -1 (those of the layer
// before) nor at least 1.
//
// Syntax:
//           AnyLayer L = Linear(W, b);
//           AnyLayer L = {W, b};
//           AnyLayer L = ReLU(size);
//
// Inputs:
//           W - weights (out, in)
//           b - bias (out)
//           size - the number of inputs of an activation; -1: those of the layer before
//
// Outputs:
//           L - one layer of a network's list
//
// See also: layer.h, pairs.cpp

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/nnLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the size of an activation is neither -1 nor at least 1.
void aux_check_inputs(int64_t size, const std::string &name) {
    if (!(size == -1 || size >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the size of " + name +
                      " is at least 1, or -1 for that of the layer before, got " +
                      std::to_string(size));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

AnyLayer::AnyLayer(Layer map, std::string name)
    : linear_(true), map_(std::move(map)), name_(std::move(name)) {}

AnyLayer::AnyLayer(const Tensor &W, const Tensor &b) : AnyLayer(Layer{W, b}, "linear") {}

AnyLayer::AnyLayer(Activation activation, std::string name, int64_t size, LayerSteps steps)
    : steps_(std::move(steps)), activation_(activation), size_(size), name_(std::move(name)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(size_, name_);
    }
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

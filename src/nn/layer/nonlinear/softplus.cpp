// softplus - the softplus of a sharpness k, an activation layer of a neural network
//
//           y = log(1 + e^(k x)) / k
//
// An activation of a network's list (layer.h): it takes its size from the layer before, at the
// start of a network from its argument; after a linear layer it is the activation of that layer's
// pair, anywhere else it gets the identity map. A sharpness of 1 is the softplus activation itself;
// any other k is three steps, k x, the softplus, then 1 / k (two pairs). Raises
// Error::wrong_input_in_constructor if the sharpness is not finite and above 0.
//
// Syntax:
//           L = Softplus();
//           L = Softplus(sharpness);
//           L = Softplus(sharpness, size);
//
// Inputs:
//           sharpness - the sharpness k, finite and positive; optional, default: 1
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
// CORA: nn/layers/nonlinear/nnSoftPlusLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/nonlinear/softplus.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/elementwise_affine.h"
#include "cora/nn/neural_network/options/activation.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The two pairs of a sharpness k != 1: k x with the softplus, then 1 / k, after `previous`.
CORA_FROM_NUMBERS Block aux_steps(int64_t n, double sharpness, int64_t previous) {
    const Tensor zero = Tensor::zeros({1});
    Layer scale = ElementwiseAffine(Tensor::from_data({sharpness}, {1}), zero, n);
    scale.source = previous;
    const Layer unscale = ElementwiseAffine(Tensor::from_data({1.0 / sharpness}, {1}), zero, n);
    return {{scale, unscale}, {Activation::softplus, Activation::identity}};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the sharpness is not finite and above 0.
void aux_check_inputs(double sharpness) {
    if (!(sharpness > 0 && std::isfinite(sharpness))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the softplus needs a finite sharpness > 0, got " + std::to_string(sharpness));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Softplus::Softplus(double sharpness, int64_t size)
    : AnyLayer(Activation::softplus, "softplus", size) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(sharpness);
    }

    // 1. sharpness 1 is the activation itself; any other k the steps around it
    if (sharpness != 1.0) {
        steps_ = [sharpness](int64_t n, int64_t previous) {
            return aux_steps(n, sharpness, previous);
        };
    }
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

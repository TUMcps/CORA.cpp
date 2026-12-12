// activation - the activation of a layer of a neural network
//
// The function a layer applies after its affine map: the identity, ReLU, sigmoid, tanh, the square,
// sign, exponential, reciprocal, product, floor, cube, inverse, sine, cosine, softplus, root,
// inverse square root and group sort. Sets that go through the network enclose each activation
// neuron by neuron; group sort works on points only, and the product on verify only.
//
// Syntax:
//           Layer layer;
//           layer.activation = Activation::relu;
//
// Options:
//           identity ... group_sort - the activation, see the enumerators below; the default of a
//             layer without activations given is relu, the last layer's identity
//
// See also: neural_network.h, random_options.h
//
// References: none (the activations are standard)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: the activations of CORA's nnActivationLayer classes, one enumerator each

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora::nn {
/// A layer's function: square, sign, reciprocal 1 / max(x, 1), product [a o b; 0] (verify only),
/// floor, cube, inverse 1 / x (x > 0), sin, cos, softplus, root sqrt x (x >= 0), inv_sqrt_root
/// x^(-1/2) (x > 0), group_sort (points only: Layer::group_size).
enum class Activation {
    /// The identity.
    identity,
    /// The rectified linear unit.
    relu,
    /// The logistic sigmoid.
    sigmoid,
    /// The hyperbolic tangent.
    tanh,
    /// The square.
    square,
    /// The sign.
    sign,
    /// The exponential.
    exp,
    /// The reciprocal.
    reciprocal,
    /// The product of the inputs.
    product,
    /// The floor.
    floor,
    /// The cube.
    cube,
    /// The inverse.
    inverse,
    /// The sine.
    sin,
    /// The cosine.
    cos,
    /// The softplus.
    softplus,
    /// The root.
    root,
    /// The inverse square root.
    inv_sqrt_root,
    /// The group sort.
    group_sort
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// priv_zono_lines - the line of an activation in the batched zonotope, by its name
//
// Picks the line of an activation other than ReLU and Singh's sigmoid and tanh: the chord-tangent
// band of the square, the steps' ranges, the chords of exp and the reciprocals, the cube, sin and
// cos, the monotone lines and the line by the extreme points (priv_bounds_line.cpp). No formula is
// here.
//
// See also: priv_zono_batch.h, priv_bounds_line.cpp, evaluate.cpp

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA has no zonotope line of these activations
// CORA.cpp: coracpp/neuralNetwork/zono_lines

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_zono_batch.h"

#include <string>

namespace cora::nn {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The choice of the line --------------------------------------------------------------------------

/// The line of the activation: each formula is in the file that its test names.
PrivLine aux_other_line(Activation activation, const Tensor &l, const Tensor &u,
                        const std::string &poly_method) {
    // x^2 has one line in both methods
    if (activation == Activation::square) {
        return priv_square_line(l, u);
    }

    // the sign's line
    if (activation == Activation::sign) {
        return priv_sign_line(l, u);
    }

    // the floor's line
    if (activation == Activation::floor) {
        return priv_floor_line(l, u);
    }

    // the exp's line
    if (activation == Activation::exp) {
        return priv_exp_line(l, u);
    }

    // the reciprocal's line
    if (activation == Activation::reciprocal) {
        return priv_reciprocal_line(l, u);
    }

    // the cube's line
    if (activation == Activation::cube) {
        return priv_cube_line(l, u);
    }

    // the inverse's line
    if (activation == Activation::inverse) {
        return priv_inverse_line(l, u);
    }

    // the sin's or cos's line
    if (activation == Activation::sin || activation == Activation::cos) {
        return priv_trig_line(l, u, activation == Activation::cos);
    }

    // refused: a product's line needs its set
    if (activation == Activation::product) {
        CORA_FAIL(Error::not_supported, "a product's line needs its set");
    }
    // softplus, root and inv_sqrt_root: Singh's line is the one line of both methods
    if (activation == Activation::softplus || activation == Activation::root ||
        activation == Activation::inv_sqrt_root) {
        return priv_monotone_line(activation, l, u, false);
    }

    // refused: a group sort has no line
    if (activation == Activation::group_sort) {
        CORA_FAIL(Error::not_supported, "a group sort has no line (CORA throws too)");
    }

    // Singh's line, by the options' line
    if (poly_method == "singh") {
        return priv_line(activation, l, u, NnOptions{});
    }

    // the line by the bounds
    if (poly_method == "bounds") {
        return priv_bounds_line(activation, l, u);
    }

    // refused: no other method exists
    CORA_FAIL(Error::wrong_field_value,
              "the poly_method '" + poly_method + "' is unknown; use 'bounds' or 'singh'");
}

} // namespace


// ===========================================  MAIN  =========================================== //


// The line ----------------------------------------------------------------------------------------

PrivLine priv_other_line(Activation activation, const Tensor &l, const Tensor &u,
                         const std::string &poly_method) {
    // 1. the line of the activation
    return aux_other_line(activation, l, u, poly_method);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

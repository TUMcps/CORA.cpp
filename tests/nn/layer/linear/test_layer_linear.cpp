// test_layer_linear - the dense linear layer: W x + b
//
// The layer is the pair (W, b) of a network, its short form {W, b} the same; two linear layers get
// the identity between them; weights that are no matrix and a bias of the wrong length are refused.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnLinearLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_layer_and_its_short_form(const std::string &b) {
    const Tensor W({{1.0, -1.0}, {0.5, 2.0}}), bias({0.25, -0.5});
    const NeuralNetwork named({Linear(W, bias)}), short_form({{W, bias}});
    check(named.pairs().layers.size() == 1 && test::close(named.pairs().layers[0].W, W, 0.0) &&
              test::close(short_form.pairs().layers[0].W, W, 0.0) &&
              named.pairs().activations == std::vector<Activation>{Activation::identity},
          b + ": one pair with the identity");
    check(test::close(named.evaluate(Tensor({{1.0, 2.0}})), {-0.75, 4.0}, 1e-15), b + ": W x + b");
    // two linear layers: the identity between them, no hidden activation
    const NeuralNetwork two({Linear(W, bias), Linear(W, bias)});
    check(two.pairs().activations ==
              std::vector<Activation>{Activation::identity, Activation::identity},
          b + ": two pairs with the identity");
}

void wrong_inputs_are_refused(const std::string &b) {
    const Tensor W({{1.0, -1.0}, {0.5, 2.0}});
    check(test::raises([&] { Linear(W, Tensor({0.0, 0.0, 0.0})); },
                       Error::wrong_input_in_constructor),
          b + ": a bias of the wrong length");
    check(test::raises([&] { Linear(Tensor({1.0, 2.0}), Tensor({0.0})); },
                       Error::wrong_input_in_constructor),
          b + ": weights that are no matrix");
    check(test::raises([&] { NeuralNetwork({Linear(W, Tensor({0.0, 0.0})), ReLU(3)}); },
                       Error::wrong_input_in_constructor),
          b + ": an activation of another size after it");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(Linear(W, Tensor({0.0, 0.0})).outputs() == 2, b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_layer_and_its_short_form(b);
        wrong_inputs_are_refused(b);
    });
    return test::finish("Linear layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

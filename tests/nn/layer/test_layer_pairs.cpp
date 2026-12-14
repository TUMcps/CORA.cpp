// test_layer_pairs - a network's list of layers as its pairs (linear map, activation)
//
// Each rule of the normalization: a linear layer and an activation are one pair, two linear layers
// get the identity between them, an activation without a linear layer before it gets the identity
// map, a layer of several steps adds its pairs (an activation after them joins the last); the size
// of an activation at the start; the same networks as the pairs they stand for, on points and sets;
// the refusals.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA stores the layers as written; this port stores the pairs (#484)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/identity.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/sigmoid.h"
#include "cora/nn/layer/nonlinear/softmax.h"
#include "cora/nn/layer/nonlinear/softplus.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/layer/other/composite.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Acts = std::vector<Activation>;

/// Whether a block holds the maps (by their matrices and biases) and the activations of another.
bool aux_same(const Block &a, const Block &b) {
    bool same = a.activations == b.activations && a.layers.size() == b.layers.size();
    for (std::size_t k = 0; same && k < a.layers.size(); ++k) {
        same = test::close(a.layers[k].dense(), b.layers[k].dense(), 0.0) &&
               test::close(a.layers[k].b, b.layers[k].b, 0.0) &&
               a.layers[k].source == b.layers[k].source;
    }
    return same;
}

void the_rules(const std::string &b) {
    const Linear A(Tensor({{1.0, -1.0}, {0.5, 2.0}}), Tensor({0.25, -0.5})),
        B(Tensor({{2.0, 1.0}}), Tensor({0.5}));
    // a linear layer and an activation are one pair
    check(aux_same(AnyLayer::pairs({A, ReLU(), B}),
                   Block{{A, B}, Acts{Activation::relu, Activation::identity}}),
          b + ": a linear layer and an activation are one pair");
    // two linear layers get the identity between them
    check(aux_same(AnyLayer::pairs({A, B}),
                   Block{{A, B}, Acts{Activation::identity, Activation::identity}}),
          b + ": the identity between two linear layers");
    // an activation without a linear layer before it gets the identity map
    check(aux_same(AnyLayer::pairs({A, ReLU(), Tanh()}),
                   Block{{A, Identity(2)}, Acts{Activation::relu, Activation::tanh}}),
          b + ": the identity map of a second activation");
    check(aux_same(AnyLayer::pairs({Sigmoid(2), A}),
                   Block{{Identity(2), A}, Acts{Activation::sigmoid, Activation::identity}}),
          b + ": the identity map of an activation at the start");
    // a layer of several steps adds its pairs, the softmax two after the open pair of A
    const Block soft = AnyLayer::pairs({A, Softmax()});
    check(soft.layers.size() == 3 && soft.activations[0] == Activation::identity,
          b + ": a softmax adds its two pairs");
    // a softplus of sharpness 2 ends with its unscaling map: a ReLU after it joins that pair
    const Block sharp = AnyLayer::pairs({A, Softplus(2.0), ReLU()});
    const Block sharp_alone = AnyLayer::pairs({A, Softplus(2.0)});
    check(sharp.layers.size() == sharp_alone.layers.size() &&
              sharp.activations.back() == Activation::relu,
          b + ": an activation after the steps joins their last pair");
    // the size of the input, given to pairs
    check(aux_same(AnyLayer::pairs({ReLU()}, 3), Block{{Identity(3)}, Acts{Activation::relu}}),
          b + ": the size of the input");
}

void the_same_networks_as_the_pairs(const std::string &b) {
    const Linear A(Tensor({{1.0, -1.0}, {0.5, 2.0}}), Tensor({0.25, -0.5})),
        B(Tensor({{2.0, 1.0}, {-1.0, 0.5}}), Tensor({0.5, 0.0}));
    // the list and the pairs it stands for: bit-identical on points and on a zonotope
    const NeuralNetwork list({Sigmoid(2), A, ReLU(), B, Tanh(), Tanh()});
    const NeuralNetwork pairs(
        cora::nn::detail::Pairs{}, {Identity(2), A, B, Identity(2)},
        {Activation::sigmoid, Activation::relu, Activation::tanh, Activation::tanh});
    const Tensor x({{0.3, -0.7}, {1.5, 2.0}});
    check(test::close(list.evaluate(x), pairs.evaluate(x), 0.0), b + ": the same on points");
    // sets take matrices: a list of dense maps on a zonotope
    const NeuralNetwork dense_list({A, ReLU(), B, Tanh()});
    const NeuralNetwork dense_pairs(cora::nn::detail::Pairs{}, {A, B},
                                    {Activation::relu, Activation::tanh});
    const sets::Zonotope X(Tensor({0.3, -0.7}), Tensor({{0.1, 0.0}, {0.05, 0.2}}));
    check(test::close(dense_list.evaluate(X).generators(), dense_pairs.evaluate(X).generators(),
                      0.0) &&
              test::close(dense_list.evaluate(X).center(), dense_pairs.evaluate(X).center(), 0.0),
          b + ": the same on a zonotope");
}

void wrong_lists_are_refused(const std::string &b) {
    const Linear A(Tensor({{1.0, -1.0}, {0.5, 2.0}}), Tensor({0.25, -0.5}));
    // an empty list, and sizes that are missing or do not fit
    check(test::raises([] { NeuralNetwork(std::vector<AnyLayer>{}); },
                       Error::wrong_input_in_constructor),
          b + ": no layers");
    check(test::raises([] { NeuralNetwork({ReLU()}); }, Error::wrong_input_in_constructor),
          b + ": an activation at the start without its size");
    check(test::raises([&] { NeuralNetwork({A, ReLU(3)}); }, Error::wrong_input_in_constructor),
          b + ": a size other than the layer before's");
    // an input of no values, and a size after a composite
    check(test::raises([&] { AnyLayer::pairs({A}, 0); }, Error::wrong_input_in_constructor),
          b + ": an input of no values");
    check(test::raises(
              [&] { NeuralNetwork({A, Composite({{ReLU()}, {}}, Aggregation::add), ReLU(3)}); },
              Error::wrong_input_in_constructor),
          b + ": a size after a composite other than its output's");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(AnyLayer::pairs({A, ReLU()}).layers.size() == 1, b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_rules(b);
        the_same_networks_as_the_pairs(b);
        wrong_lists_are_refused(b);
    });
    return test::finish("AnyLayer::pairs layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

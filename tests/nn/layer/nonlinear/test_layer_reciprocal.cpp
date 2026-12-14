// test_layer_reciprocal - the reciprocal layer, a step of the softmax
//
// At the start of a network the layer takes its size, after a linear layer the size of that layer;
// it is the activation of the pair before it, or of the identity map: the same network as the
// pairs it stands for, on points.

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the step of this port's softmax has no CORA layer

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/identity.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/neural_network/neural_network.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two networks hold the same pairs: the same maps and the same activations.
bool aux_same_pairs(const NeuralNetwork &a, const NeuralNetwork &b) {
    bool same = a.pairs().activations == b.pairs().activations &&
                a.pairs().layers.size() == b.pairs().layers.size();
    for (std::size_t k = 0; same && k < a.pairs().layers.size(); ++k) {
        same = test::close(a.pairs().layers[k].dense(), b.pairs().layers[k].dense(), 0.0) &&
               test::close(a.pairs().layers[k].b, b.pairs().layers[k].b, 0.0);
    }
    return same;
}

void the_layer_is_its_pair(const std::string &b) {
    const Tensor W({{1.0, -1.0}, {0.5, 2.0}}), bias({0.25, -0.5});
    // after a linear layer: the activation of that layer's pair
    const NeuralNetwork after({Linear(W, bias), Reciprocal()});
    check(aux_same_pairs(after, NeuralNetwork(cora::nn::detail::Pairs{}, {Linear(W, bias)},
                                              {Activation::reciprocal})),
          b + ": the activation of the linear layer before");
    // at the start, with its size: the identity map before it
    const NeuralNetwork start({Reciprocal(2)});
    check(aux_same_pairs(start, NeuralNetwork(cora::nn::detail::Pairs{}, {Identity(2)},
                                              {Activation::reciprocal})),
          b + ": the identity map at the start");
    check(start.pairs().layers.size() == 1 && start.input_dim() == 2,
          b + ": one pair of two inputs");
}

void wrong_sizes_are_refused(const std::string &b) {
    const Tensor W({{1.0, -1.0}, {0.5, 2.0}}), bias({0.25, -0.5});
    check(test::raises([] { NeuralNetwork({Reciprocal()}); }, Error::wrong_input_in_constructor),
          b + ": no size at the start");
    check(test::raises([&] { NeuralNetwork({Linear(W, bias), Reciprocal(3)}); },
                       Error::wrong_input_in_constructor),
          b + ": a size other than the layer before's");
    check(test::raises([] { Reciprocal(0); }, Error::wrong_input_in_constructor),
          b + ": a size of 0");
    {
        // a valid call without checks
        ChecksScope off(false);
        check(NeuralNetwork({Linear(W, bias), Reciprocal(2)}).output_dim() == 2,
              b + ": a valid call without checks");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_layer_is_its_pair(b);
        wrong_sizes_are_refused(b);
    });
    return test::finish("Reciprocal layer");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

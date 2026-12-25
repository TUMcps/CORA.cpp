// test_lean_nn_normal_form - the normal form of a network against CORALean
//
// normal_form of dense chains with identity layers between and after the activations against
// neuralNetwork.normalForm, bit for bit. In a file of its own: the operation's theorem has a
// hypothesis that is not proven, and one such operation keeps a whole file from certifying.

// Authors:       Claude Opus 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/getNormalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/neural_network/neural_network.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A dense chain of the sizes (in, then each layer's outputs) and the activations, one per layer.
NeuralNetwork aux_chain(oracle::Random &rnd, const std::vector<int64_t> &sizes,
                        const std::vector<Activation> &activations) {
    std::vector<Layer> layers;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        layers.push_back(
            Linear(rnd.matrix(sizes[k + 1], sizes[k]) * 0.5, rnd.point(sizes[k + 1]) * 0.25));
    }
    return NeuralNetwork(cora::nn::detail::Pairs{}, layers, activations);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.normalForm", [&](oracle::Random &rnd) {
        const Activation id = Activation::identity, relu = Activation::relu;
        const std::vector<std::pair<std::vector<int64_t>, std::vector<Activation>>> chains{
            {{3, 4, 5, 2}, {relu, relu, id}},
            {{3, 4, 4, 5, 2}, {id, relu, id, id}},
            {{2, 3, 4, 3, 3, 2}, {id, Activation::sigmoid, id, Activation::tanh, id}},
            {{4, 3, 3}, {id, id}}};
        for (std::size_t t = 0; t < chains.size(); ++t) {
            const NeuralNetwork nn = aux_chain(rnd, chains[t].first, chains[t].second);
            const NeuralNetwork mine = nn.normal_form();
            const std::vector<lean::NnDense> theirs = lean::normal_form(nn);
            const std::string what = "normalForm " + std::to_string(t);
            oracle::check(what + " layers", int64_t(mine.pairs().layers.size()),
                          int64_t(theirs.size()));
            // each fused layer and the name of its activation
            for (std::size_t k = 0; k < theirs.size() && k < mine.pairs().layers.size(); ++k) {
                const std::string at = what + " layer " + std::to_string(k);
                oracle::check(at + " W", mine.pairs().layers[k].W, theirs[k].W);
                oracle::check(at + " b", mine.pairs().layers[k].b, theirs[k].b);
                const Activation a = mine.pairs().activations[k];
                const std::string name = a == relu                  ? "relu"
                                         : a == Activation::sigmoid ? "sigmoid"
                                         : a == Activation::tanh    ? "tanh"
                                                                    : "identity";
                oracle::check(at + " activation", name == theirs[k].activation, true);
            }
        }
    });
    return test::finish("lean nn normal form");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

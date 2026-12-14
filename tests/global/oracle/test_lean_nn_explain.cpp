// test_lean_nn_explain - the explanation of a ReLU chain, against CORALean
//
// CORA.cpp against the oracle, bit for bit: the features that explain's method standard frees on
// the order given, in-order and by the sensitivity, with the class of the point as label, a few
// radii and an image of size (1, 2, 2).

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/explain.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/neural_network/options/explain_options.h"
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

/// The class of the point: the largest output.
int64_t aux_class(const NeuralNetwork &nn, const Tensor &x) {
    const std::vector<double> y = nn.evaluate(x.expand_dims(0)).data();
    int64_t best = 0;
    for (std::size_t i = 1; i < y.size(); ++i) {
        if (y[i] > y[std::size_t(best)]) {
            best = int64_t(i);
        }
    }
    return best;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const Activation id = Activation::identity, relu = Activation::relu;
    const std::vector<std::pair<std::vector<int64_t>, std::vector<Activation>>> chains{
        {{3, 2}, {relu}},
        {{4, 5, 3}, {relu, id}},
        {{3, 4, 3}, {id, relu}},
        {{2, 3, 2, 3}, {relu, relu, id}}};

    // the freed features of the method standard
    oracle::run("neuralNetwork.explain", [&](oracle::Random &rnd) {
        for (std::size_t t = 0; t < chains.size(); ++t) {
            const NeuralNetwork nn = aux_chain(rnd, chains[t].first, chains[t].second);
            const int64_t n = nn.input_dim();
            for (const double eps : {0.1, 0.75, 2.0}) {
                const Tensor x = rnd.point(n);
                const int64_t label = aux_class(nn, x);
                for (const std::string method : {"in-order", "sensitivity"}) {
                    ExplainOptions o;
                    o.feat_order_method = method;
                    const Explanation mine = nn.explain(x, label, eps, o);
                    const std::string what = "explain chain " + std::to_string(t) + " " + method +
                                             " eps " + std::to_string(eps);
                    oracle::check(what, mine.freed,
                                  lean::explain(nn, x, label, eps, mine.feat_order));
                }
            }
        }
        // an image of one channel, 2 x 2 pixels
        const NeuralNetwork img = aux_chain(rnd, {4, 3, 2}, {relu, id});
        const Tensor x = rnd.point(4);
        ExplainOptions o;
        o.feat_order_method = "snake";
        o.input_size = {1, 2, 2};
        const Explanation mine = img.explain(x, aux_class(img, x), 0.2, o);
        oracle::check("explain image", mine.freed,
                      lean::explain(img, x, aux_class(img, x), 0.2, mine.feat_order, {1, 2, 2}));
    });
    return test::finish("lean nn explain");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

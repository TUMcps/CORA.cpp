// test_lean_checks_weights - the weights of castWeights, initWeights and a copied network
//
// castWeights rounds every weight and bias to float32, initWeights "glorot" draws within
// +-1 / sqrt(inputs) and a copy keeps the weights: the oracle checks each exactly over the
// rationals.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/castWeights.m [checked]
// ORACLE: nn/@neuralNetwork/initWeights.m [one-sided]
// ORACLE: nn/@neuralNetwork/copyNeuralNetwork.m [checked]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/neural_network/neural_network.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A dense network of the sizes, its weights random.
NeuralNetwork aux_chain(oracle::Random &rnd, const std::vector<int64_t> &sizes) {
    std::vector<Layer> layers;
    std::vector<Activation> activations;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        layers.push_back(
            Linear(rnd.matrix(sizes[k + 1], sizes[k]) * 0.5, rnd.point(sizes[k + 1]) * 0.25));
        activations.push_back(Activation::relu);
    }
    return NeuralNetwork(cora::nn::detail::Pairs{}, layers, activations);
}

/// The request of checkClose.
Json aux_close(const std::vector<double> &w, const std::vector<double> &w2, double rel) {
    return Json::object()
        .set("n", Json(int64_t(w.size())))
        .set("rel", lean::wire_scalars({rel}))
        .set("abs", lean::wire_scalars({rel == 0.0 ? 0.0 : 1e-45}))
        .set("w", vec(w))
        .set("w2", vec(w2));
}

void aux_cast(oracle::Random &rnd) {
    for (const auto &sizes : {std::vector<int64_t>{3, 2}, {4, 5, 3}}) {
        const NeuralNetwork nn = aux_chain(rnd, sizes);
        const NeuralNetwork single = nn.to(DType::float32);
        for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
            // the weights and the biases of every layer
            for (const bool bias : {false, true}) {
                const auto &L = nn.pairs().layers[k], &S = single.pairs().layers[k];
                const std::vector<double> w = (bias ? L.b : L.W).data();
                const std::vector<double> w2 = (bias ? S.b : S.W).to(DType::float64).data();
                // half a unit in the last place of float32
                yes("castWeights", "neuralNetwork.checkClose", aux_close(w, w2, 0x1p-24));
                no("an exact copy asked of a cast", "neuralNetwork.checkClose",
                   aux_close(w, w2, 0.0));
                std::vector<double> off = w2;
                off[0] *= 1.001;
                no("another weight", "neuralNetwork.checkClose", aux_close(w, off, 0x1p-24));
            }
        }
    }
}

void aux_init(oracle::Random &rnd) {
    // every layer of two networks, two seeds
    for (const auto &sizes : {std::vector<int64_t>{3, 2}, {8, 16, 3}}) {
        const NeuralNetwork nn = aux_chain(rnd, sizes);
        for (const uint64_t seed : {1, 2}) {
            const NeuralNetwork fresh = nn.init_weights("glorot", seed);
            // within the bound, and one weight beyond it
            for (const auto &L : fresh.pairs().layers) {
                const auto ask = [&](const std::vector<double> &w) {
                    return Json::object()
                        .set("n", Json(int64_t(w.size())))
                        .set("tol", lean::wire_scalars({1e-12}))
                        .set("k", Json(L.inputs()))
                        .set("w", vec(w));
                };
                // the drawn weights, then one out of range
                std::vector<double> w = L.W.data();
                yes("initWeights", "neuralNetwork.checkWeightBound", ask(w));
                w[0] = 1.5 / std::sqrt(double(L.inputs()));
                no("a weight out of the range", "neuralNetwork.checkWeightBound", ask(w));
            }
        }
    }
}

void aux_copy(oracle::Random &rnd) {
    for (const auto &sizes : {std::vector<int64_t>{3, 2}, {4, 5, 3}}) {
        const NeuralNetwork nn = aux_chain(rnd, sizes);
        // the copy is what is checked
        const NeuralNetwork copy = nn; // NOLINT(performance-unnecessary-copy-initialization): copy
        for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
            const std::vector<double> w = nn.pairs().layers[k].W.data();
            std::vector<double> w2 = copy.pairs().layers[k].W.data();
            yes("copyNeuralNetwork", "neuralNetwork.checkClose", aux_close(w, w2, 0.0));
            w2[0] += 1e-9;
            no("a weight that differs", "neuralNetwork.checkClose", aux_close(w, w2, 0.0));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.checkClose")) {
        return test::finish("lean checks weights");
    }
    // the fixed seed of this test
    oracle::Random rnd(40010);
    aux_cast(rnd);
    aux_init(rnd);
    aux_copy(rnd);
    return test::finish("lean checks weights");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

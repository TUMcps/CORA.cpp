// test_lean_nn_verify_splits - the VNN-COMP presets that split neurons, against CORALean
//
// NeuralNetwork::verify at vnncomp_options of cora (all ReLU rows and a remembered neuron split),
// relusplitter (relu-bab), challenging_certified_training (crown-bab on CROWN's windows), cifar100,
// tinyimagenet, yolo (max pooling), linearizenn and cersyve (residual networks) against CORALean,
// bit for bit on lean, on small networks of each benchmark's architecture. The changes of the
// presets' options are test_lean_nn_verify_presets.cpp's.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/verify.m
// ORACLE: coracpp/neuralNetwork/split_memory
// ORACLE: coracpp/neuralNetwork/crown_windows
// ORACLE: coracpp/neuralNetwork/crown_bab
// ORACLE: coracpp/neuralNetwork/verify_relu_bab

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/nonlinear/max_pool2d.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A convolution, max pooling and a linear layer on one channel of size x size, as yolo's.
NeuralNetwork aux_pool_net(oracle::Random &rnd, int64_t size, int64_t channels, int64_t outputs) {
    const int64_t inner = size - 2, pooled = inner / 2;
    const Tensor K = rnd.matrix(channels, 9) * 0.3;
    return NeuralNetwork(
        {Conv2d(K.reshape({channels, 1, 3, 3}), rnd.point(channels * inner * inner) * 0.1,
                {1, size, size}, {}),
         ReLU(),
         MaxPool2d({2, 2}, {channels, inner, inner}),
         ReLU(),
         {rnd.matrix(outputs, channels * pooled * pooled) * 0.2, rnd.point(outputs) * 0.1}});
}

/// cora on a dense chain (all ReLU rows and a remembered neuron split).
void aux_check_cora(oracle::Random &rnd) {
    const NeuralNetwork dense = aux_net(rnd, {4, 10, 10, 3}, 0.6);
    aux_check_preset(rnd, "cora_2024", dense, 4, 3, 0.3, {-0.8, -0.2, 0.01}, 5);
}

/// linearizenn, cersyve, cifar100, tinyimagenet and relusplitter on residual networks, and
/// relusplitter on a dense chain.
void aux_check_graphs(oracle::Random &rnd) {
    const NeuralNetwork dense = aux_net(rnd, {4, 10, 10, 3}, 0.6);
    for (int kind = 0; kind < 3; ++kind) {
        const NeuralNetwork graph = aux_graph_net(rnd, kind);
        for (const std::string benchmark :
             {"linearizenn_2024", "cersyve_2025", "relusplitter_2025"}) {
            aux_check_preset(rnd, benchmark, graph, 3, 3, 0.35, {-1.0, -0.2, 0.01}, 5, false);
        }
        // crown-bab's trees of the two blocks (kind 2) grow past the test's time
        if (kind < 2) {
            aux_check_preset(rnd, "cifar100_2024", graph, 3, 3, 0.35, {-1.0, -0.2, 0.01}, 5, false);
            aux_check_preset(rnd, "tinyimagenet_2024", graph, 3, 3, 0.35, {-0.2}, 5, false);
        }
    }
    aux_check_preset(rnd, "relusplitter_2025", dense, 4, 3, 0.3, {-0.8, -0.2, 0.01}, 5, false);
}

/// The presets on convolutions: the windows of challenging_certified_training, and yolo's max
/// pooling (plain CROWN's bounds: large trees but at a small radius).
void aux_check_windows(oracle::Random &rnd) {
    const std::vector<double> gaps = {-0.3, -0.08, 0.01};
    for (const std::string benchmark : {"challenging_certified_training_2025", "cifar100_2024"}) {
        const NeuralNetwork conv = aux_conv_net(rnd, 7, 2, 3);
        aux_check_preset(rnd, benchmark, conv, 49, 3, 0.05, gaps, 4, false);
    }
    const NeuralNetwork pool = aux_pool_net(rnd, 6, 2, 3);
    aux_check_preset(rnd, "yolo_2023", pool, 36, 3, 0.02, {-0.05, 0.01}, 4, false);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_cora(rnd);
        }
    });
    oracle::run("neuralNetwork.verifyReluBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_graphs(rnd);
        }
    });
    oracle::run("neuralNetwork.verifyCrownBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_windows(rnd);
        }
    });
    return test::finish("verify's splitting VNN-COMP presets against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

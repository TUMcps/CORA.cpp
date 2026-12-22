// test_lean_nn_verify_presets - the VNN-COMP presets with a proven verdict against CORALean
//
// NeuralNetwork::verify at vnncomp_options of acasxu, tllverifybench, sat_relu, safenlp, malbeware,
// collins_rul_cnn and metaroom against CORALean, bit for bit on lean, on small networks of each
// benchmark's architecture (dense ReLU chains; convolution chains for the last three). The options
// are the preset's: fourier_motzkin_order "cora", exact_backprop, the heuristics, whose choices go
// to the oracle, and safenlp's steps of affine-bab apart from the pass that decides, whose
// multipliers go to it. Changed: the attack before the branch and bound (verifyPgd's, its own test)
// is left out, the batches are bounded, and the search dtype is float64 (the lean backend has no
// float32; the deciding pass is float64 in the preset as well). The long tier adds a real
// controller network of the ARCH benchmarks and a convolution net past collins_rul_cnn's limit of
// error slots.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/verify.m
// ORACLE: coracpp/neuralNetwork/verify_bounding
// ORACLE: coracpp/neuralNetwork/crown_bounds
// ORACLE: coracpp/neuralNetwork/crown_bab

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "benchmark_data.h" // NOLINT(misc-include-cleaner): CMake adds its folder by this name
#include "benchmark_neur_net.h"

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The presets of the dense benchmarks, on small chains of their shapes.
void aux_check_dense(oracle::Random &rnd) {
    const std::vector<double> gaps = {-1.5, -0.5, -0.12, 0.01};
    // acasxu: 5 inputs, six ReLU layers, 5 outputs; the zonotope's slopes
    const NeuralNetwork acas = aux_net(rnd, {5, 6, 6, 6, 6, 6, 6, 5}, 0.6);
    aux_check_preset(rnd, "acasxu_2023", acas, 5, 5, 0.08, gaps, 5);
    // tllverifybench: 2 inputs, one output
    const NeuralNetwork tll = aux_net(rnd, {2, 12, 12, 1}, 0.6);
    aux_check_preset(rnd, "tllverifybench_2023", tll, 2, 1, 0.5, gaps, 6);
    // sat_relu: CORA's bounding without CROWN
    const NeuralNetwork sat = aux_net(rnd, {4, 10, 10, 2}, 0.6);
    aux_check_preset(rnd, "sat_relu", sat, 4, 2, 0.4, gaps, 6);
    // safenlp: one hidden layer, crown-bab with affine-bab, Polyak's steps in float32
    const NeuralNetwork nlp = aux_net(rnd, {6, 16, 2}, 0.7);
    aux_check_preset(rnd, "safenlp_2024", nlp, 6, 2, 0.4, gaps, 6);
}

/// The presets of the convolution benchmarks, on small convolution chains.
void aux_check_conv(oracle::Random &rnd) {
    const std::vector<double> gaps = {-0.3, -0.08, 0.01};
    for (const std::string benchmark : {"malbeware", "collins_rul_cnn_2022", "metaroom_2023"}) {
        const NeuralNetwork nn = aux_conv_net(rnd, 7, 2, 3);
        aux_check_preset(rnd, benchmark, nn, 49, 3, 0.15, gaps, 4);
    }
}

/// A network of ARCH's controllers (a dense ReLU chain), and a convolution net with more crossing
/// neurons in a layer than the error slots of collins_rul_cnn's preset (100).
void aux_check_long(oracle::Random &rnd) {
    const std::string folder =
        (std::filesystem::path(__FILE__).parent_path() / "../../.." / "examples/data/benchmarks")
            .lexically_normal()
            .string();
    test::set_env("CORACPP_BENCHMARK_DATA", folder.c_str());
    const NeuralNetwork acc = bench::load_network("acc");
    aux_check_preset(rnd, "acasxu_2023", acc, acc.input_dim(), acc.output_dim(), 0.2, {-0.05, 0.01},
                     4, false);
    // 200 neurons in the first layer: the limit is in the first batch's propagation
    const NeuralNetwork large = aux_conv_net(rnd, 11, 8, 3);
    aux_check_preset(rnd, "collins_rul_cnn_2022", large, 121, 3, 0.4, {0.01}, 2, false);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_dense(rnd);
        }
    });
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_conv(rnd);
        }
    });
    if (test::long_tier()) {
        oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
            if (oracle::pass() == "lean") {
                aux_check_long(rnd);
            }
        });
    }
    return test::finish("verify's VNN-COMP presets against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

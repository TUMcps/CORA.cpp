// test_neural_network_verify_overflow_paths - overflowing networks on the paths of the presets
//
// Each new path of verify (residual networks, max pooling, remembered neuron splits, CROWN's
// windows, relu-bab) on a network whose property holds, verified, and on the same network with its
// output layer scaled past float64's range: an overflowed bound decides nothing, so no "unsat".

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: nn/@neuralNetwork/verify.m
// PROPERTY: coracpp/neuralNetwork/verify_relu_bab
// PROPERTY: coracpp/neuralNetwork/split_memory
// PROPERTY: coracpp/neuralNetwork/crown_windows

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/nonlinear/max_pool2d.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A tensor of the shape filled with v.
Tensor aux_filled(const std::vector<int64_t> &shape, double v) {
    int64_t n = 1;
    for (const int64_t s : shape) {
        n *= s;
    }
    return Tensor::from_data(std::vector<double>(std::size_t(n), v), shape);
}

/// The output layer of a network: its outputs are scale (sum of the inputs + 1).
Layer aux_out(int64_t inputs, double scale) {
    return Layer{aux_filled({1, inputs}, scale), aux_filled({1}, scale)};
}

/// A dense ReLU chain from 2 inputs.
NeuralNetwork aux_dense(double scale) {
    const Layer hidden{aux_filled({3, 2}, 0.5), aux_filled({3}, 0.1)};
    return {cora::nn::detail::Pairs{},
            {hidden, aux_out(3, scale)},
            {Activation::relu, Activation::identity}};
}

/// The same with a skip of the input to the output.
NeuralNetwork aux_graph(double scale) {
    const Layer hidden{aux_filled({3, 2}, 0.5), aux_filled({3}, 0.1)};
    Layer out = aux_out(3, scale);
    out.residuals = {
        {-1, std::make_shared<Layer>(Layer{aux_filled({1, 2}, scale), aux_filled({1}, 0.0)})}};
    return {cora::nn::detail::Pairs{}, {hidden, out}, {Activation::relu, Activation::identity}};
}

/// Two convolutions with ReLUs, a max pooling where asked, and the output layer.
NeuralNetwork aux_conv(double scale, bool pool) {
    const Tensor K = aux_filled({2, 1, 3, 3}, 0.1), K2 = aux_filled({2, 2, 3, 3}, 0.1);
    const Conv2d first(K, aux_filled({32}, 0.1), {1, 6, 6}, {});
    if (pool) {
        return NeuralNetwork(
            {first, ReLU(), MaxPool2d({2, 2}, {2, 4, 4}), ReLU(), aux_out(8, scale)});
    }
    return NeuralNetwork({first, ReLU(), Conv2d(K2, aux_filled({8}, 0.1), {2, 4, 4}, {}), ReLU(),
                          aux_out(8, scale)});
}

/// Verify's verdict on the inputs [0, 1]^n with the unsafe set y <= -1, which no input reaches.
std::string aux_verdict(const NeuralNetwork &nn, const NnVerifyOptions &o) {
    const int64_t n = nn.input_dim();
    NnProperty p;
    p.lo = aux_filled({1, n}, 0.0);
    p.hi = aux_filled({1, n}, 1.0);
    p.A = aux_filled({1, 1, 1}, 1.0);
    p.b = aux_filled({1, 1}, -1.0);
    p.poly_case = {0};
    return nn.verify(p, 10, o).status;
}

/// The finite network is verified, the overflowing one is not.
void aux_case(const std::string &what, const NeuralNetwork &finite, const NeuralNetwork &huge,
              const NnVerifyOptions &o) {
    const std::string fine = aux_verdict(finite, o), over = aux_verdict(huge, o);
    check(fine == "unsat", what + ": the finite network is verified, got " + fine);
    check(over != "unsat", what + ": the overflowing network is not unsat");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    constexpr double kHuge = 1e308;
    NnVerifyOptions o = vnncomp_options("linearizenn");
    o.falsification_method = "center";
    o.max_verif_iter = 4;
    aux_case("residual network", aux_graph(1.0), aux_graph(kHuge), o);
    aux_case("max pooling", aux_conv(1.0, true), aux_conv(kHuge, true), o);

    NnVerifyOptions split = o;
    split.num_neuron_splits = 1;
    aux_case("remembered neuron splits", aux_dense(1.0), aux_dense(kHuge), split);

    NnVerifyOptions relu = vnncomp_options("relusplitter");
    relu.falsification_method = "center";
    relu.max_verif_iter = 4;
    aux_case("relu-bab", aux_dense(1.0), aux_dense(kHuge), relu);
    aux_case("relu-bab on a residual network", aux_graph(1.0), aux_graph(kHuge), relu);

    NnVerifyOptions windows = vnncomp_options("challenging_certified_training");
    windows.falsification_method = "center";
    windows.max_verif_iter = 4;
    aux_case("CROWN's windows", aux_conv(1.0, false), aux_conv(kHuge, false), windows);
    return test::finish("verify on overflowing networks");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

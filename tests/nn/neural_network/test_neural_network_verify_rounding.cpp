// test_neural_network_verify_rounding - verify where the bounds' own rounding exceeds the margin
//
// Stored networks with large weights, biases or inputs (verify_rounding_cases.h), each with an
// unsafe set that a known input reaches: a bound of verify is off by more than the margin 1e-4
// there, so it once answered "unsat". The margin grows with the rounding (priv_rounding_margin):
// none may be verified, in either precision of the search. The estimate covers the rounding of
// random networks (two orders of summation), stays far below the margin on ordinary values, grows
// in proportion to them, and is infinite where a value may leave the float range.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify has no margin for its rounding
// PROPERTY: coracpp/neuralNetwork/rounding_margin

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "testing.h"
#include "verify_rounding_cases.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The ReLU network of the layers (W, b).
NeuralNetwork aux_network(const std::vector<std::pair<Tensor, Tensor>> &layers) {
    std::vector<AnyLayer> list;
    for (std::size_t k = 0; k < layers.size(); ++k) {
        if (k > 0) {
            list.emplace_back(ReLU());
        }
        list.emplace_back(layers[k].first, layers[k].second);
    }
    return NeuralNetwork(list);
}

NnProperty aux_property(const Tensor &lo, const Tensor &hi, const Tensor &A, const Tensor &b) {
    // one case, one polytope
    NnProperty p;
    p.lo = lo;
    p.hi = hi;
    p.A = A.expand_dims(0);
    p.b = b.expand_dims(0);
    p.poly_case = {0};
    return p;
}

/// Presets and boundings that decide in different places.
std::vector<std::pair<std::string, NnVerifyOptions>> aux_strategies() {
    std::vector<std::pair<std::string, NnVerifyOptions>> s;
    for (const std::string preset : {"lsnc_relu", "acasxu", "cora_2024", "cifar100_2024",
                                     "tllverifybench_2023", "relusplitter_2026"}) {
        s.emplace_back(preset, vnncomp_options(preset));
    }
    for (const std::string bounding : {"zonotope", "conzonotope", "zonotope-alpha"}) {
        NnVerifyOptions o;
        o.bounding_method = bounding;
        s.emplace_back(bounding, o);
    }
    for (const std::string method : {"naive", "crown-bab", "relu-bab"}) {
        NnVerifyOptions o = vnncomp_options("rounding");
        o.refinement_method = method;
        s.emplace_back(method, o);
    }
    return s;
}

/// Whether verify leaves the case open with the options, in both precisions of the search.
void aux_open(const test::RoundingCase &c, const std::string &name, NnVerifyOptions o) {
    for (const DType dtype : {DType::float32, DType::float64}) {
        o.dtype = dtype;
        o.max_verif_iter = 20;
        const NnVerifyResult r =
            aux_network(c.layers).verify(aux_property(c.lo, c.hi, c.A, c.b), 0.2, o);
        check(r.status != "unsat", c.name + ", " + name + ": reached, so not unsat");
    }
}

/// No unsafe set that is reached is verified: the first cases by every strategy, each other one by
/// the strategy that failed.
void stored_cases() {
    const std::vector<test::RoundingCase> cases = test::verify_rounding_cases();
    for (std::size_t i = 0; i < cases.size(); ++i) {
        if (i < 3) {
            for (const auto &[name, o] : aux_strategies()) {
                aux_open(cases[i], name, o);
            }
            continue;
        }
        NnVerifyOptions o = vnncomp_options(cases[i].strategy);
        if (cases[i].strategy.find("zonotope") != std::string::npos) {
            o = NnVerifyOptions{};
            o.bounding_method = cases[i].strategy;
        }
        aux_open(cases[i], cases[i].strategy, o);
    }
}

/// On random networks the estimate covers the rounding of a row: two orders of the neurons, so of
/// the products in each sum, give outputs that differ by at most the estimate.
void random_networks() {
    Rng rng(1);
    for (int trial = 0; trial < 20; ++trial) {
        // the weights of three layers, the first up to 1e9
        const int64_t n = 3, h = 24;
        const double scale = std::pow(10.0, rng.uniform(0, 9));
        std::vector<std::vector<double>> w(3);
        for (const auto &[k, size] : {std::pair{0, h * n}, {1, h * h}, {2, h}}) {
            for (int64_t i = 0; i < size; ++i) {
                w[std::size_t(k)].push_back(rng.uniform(-1, 1) * (k == 0 ? scale : 1.0));
            }
        }
        const Tensor W1 = Tensor::from_data(w[0], {h, n}), W2 = Tensor::from_data(w[1], {h, h}),
                     W3 = Tensor::from_data(w[2], {1, h});
        // the network, and the same with its neurons in the reverse order
        std::vector<int64_t> back(std::size_t(h), 0);
        for (int64_t i = 0; i < h; ++i) {
            back[std::size_t(i)] = h - 1 - i;
        }
        const Tensor zero = Tensor::zeros({h}), none = Tensor::zeros({1});
        const NeuralNetwork net = aux_network({{W1, zero}, {W2, zero}, {W3, none}});
        const NeuralNetwork turned = aux_network({{W1.take(back, 0), zero},
                                                  {W2.take(back, 1).take(back, 0), zero},
                                                  {W3.take(back, 1), none}});
        // the estimate against the gap of the two at some inputs
        const Tensor hi = Tensor({{1.0, 1.0, 1.0}});
        const double error =
            net.verify(aux_property(-hi, hi, Tensor({{1.0}}), Tensor({-1.0})), 0.05, {})
                .stats.at("peak_rounding");
        for (int point = 0; point < 10; ++point) {
            const Tensor x = Tensor::from_data(rng.uniform(3, -1.0, 1.0), {1, 3});
            const double gap = (net.evaluate(x) - turned.evaluate(x)).abs().max().item();
            check(gap <= error, "the estimate covers two orders of summation");
        }
    }
}

/// The rounding error that verify estimates (its margin where above 1e-4) for y = |scale x| on [-1,
/// 1].
double aux_rounding(double scale) {
    const NeuralNetwork net({{Tensor({{scale}, {-scale}}), Tensor({0.0, 0.0})},
                             ReLU(),
                             {Tensor({{1.0, 1.0}}), Tensor({0.0})}});
    const NnProperty p =
        aux_property(Tensor({{-1.0}}), Tensor({{1.0}}), Tensor({{1.0}}), Tensor({-1.0}));
    return net.verify(p, 0.2, NnVerifyOptions{}).stats.at("peak_rounding");
}

/// The error: far below the margin for ordinary values, in proportion to them, infinite beyond the
/// range.
void margins() {
    check(aux_rounding(1.0) < 1e-10, "ordinary values: the margin stays");
    check(aux_rounding(1e6) < 1e-6, "values of 1e6: the margin stays");
    const double large = aux_rounding(1e15);
    check(large > 0.1 && large < 1e3, "values of 1e15: about their rounding");
    check(std::fabs(aux_rounding(1e18) / large - 1e3) < 30.0, "the margin grows with the values");
    check(std::isinf(aux_rounding(1.7e308)), "beyond the float range: infinite");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        stored_cases();
        random_networks();
        margins();
    });
    return test::finish("neuralNetwork verify and its rounding");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

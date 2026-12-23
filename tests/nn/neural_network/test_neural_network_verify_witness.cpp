// test_neural_network_verify_witness - verify where three steps of CORA's verify are unsound
//
// 60 random 2-input ReLU networks (2-k-k-2, k in 4..8), each with an unsafe set y_0 - y_1 <= t at
// the 0.2% quantile of sampled outputs: every instance has unsafe inputs, so "unsat" is wrong. The
// options are CORA's preset with one neuron split, eight ReLU rows and three error slots (an
// interval center), which reach all three unsound steps of CORA's verify. No verdict is wrong, on
// every backend, with a split's side remembered at a point center only and, its rows raised, under
// an interval center too (remember_point_splits_only). CORA's isDummySplit (the children of a dummy
// split counted as verified) gave 16 of them a wrong unsat.

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kNetworks = 60;
constexpr int64_t kSamples = 50000;

/// The instance of a seed: the network and the property with its sampled unsafe inputs.
struct Instance {
    NeuralNetwork net;
    NnProperty property;
};

Instance aux_instance(int seed) {
    Rng rng(uint64_t(1000 + seed));
    std::vector<double> k(2);
    rng.uniform(k.data(), 2, 4.0, 9.0);
    const std::vector<int64_t> sizes{2, int64_t(k[0]), int64_t(k[1]), 2};
    std::vector<Layer> layers;
    for (std::size_t i = 0; i < 3; ++i) {
        std::vector<double> W(static_cast<std::size_t>(sizes[i + 1] * sizes[i])),
            b(static_cast<std::size_t>(sizes[i + 1]));
        rng.normal(W.data(), W.size(), 1.0 / std::sqrt(double(sizes[i])));
        rng.normal(b.data(), b.size(), 0.5);
        // float32 weights, as an ONNX network has
        for (double &w : W) {
            w = double(float(w));
        }
        for (double &v : b) {
            v = double(float(v));
        }
        layers.push_back(
            {Tensor::from_data(W, {sizes[i + 1], sizes[i]}), Tensor::from_data(b, {sizes[i + 1]})});
    }
    const NeuralNetwork net(cora::nn::detail::Pairs{}, layers,
                            {Activation::relu, Activation::relu, Activation::identity});
    // the 0.2% quantile of y_0 - y_1 over the box [-1, 1]^2
    std::vector<double> x(static_cast<std::size_t>(2 * kSamples), 0.0);
    rng.uniform(x.data(), x.size(), -1.0, 1.0);
    const std::vector<double> y = net.evaluate(Tensor::from_data(x, {kSamples, 2})).data();
    std::vector<double> diff(static_cast<std::size_t>(kSamples), 0.0);
    for (std::size_t i = 0; i < diff.size(); ++i) {
        diff[i] = y[2 * i] - y[2 * i + 1];
    }
    std::nth_element(diff.begin(), diff.begin() + kSamples / 500, diff.end());
    NnProperty p;
    p.lo = Tensor::from_data(std::vector<double>{-1.0, -1.0}, {1, 2});
    p.hi = Tensor::from_data(std::vector<double>{1.0, 1.0}, {1, 2});
    p.A = Tensor::from_data(std::vector<double>{1.0, -1.0}, {1, 1, 2});
    p.b = Tensor::from_data(std::vector<double>{diff[std::size_t(kSamples / 500)]}, {1, 1});
    p.poly_case = {0};
    return {net, p};
}

/// The options of the witness search: CORA's preset with splits, ReLU rows and an interval center.
NnVerifyOptions aux_options() {
    NnVerifyOptions o = cora_vnncomp_options("witness");
    o.falsification_method = "center";
    o.falsification_order = "bound-first";
    o.bab_falsification_method = "center";
    o.num_neuron_splits = 1;
    o.num_relu_constraints = 8;
    o.num_approx_err = 3;
    o.max_verif_iter = 200;
    o.mini_batch_size = 4;
    return o;
}

/// The runs of the instances under some options.
struct Runs {
    int wrong = 0;                ///< unsat, though the instance has unsafe inputs
    std::vector<double> children; ///< per instance the children of its refinements
};

/// The runs of the first `networks` instances under the options.
Runs aux_runs(const NnVerifyOptions &o, int networks = kNetworks) {
    Runs runs;
    for (int seed = 0; seed < networks; ++seed) {
        const Instance inst = aux_instance(seed);
        const NnVerifyResult r = inst.net.verify(inst.property, 20, o);
        runs.wrong += r.status == "unsat" ? 1 : 0;
        runs.children.push_back(r.stats.count("boxes") ? r.stats.at("boxes") : 0.0);
    }
    return runs;
}

/// Both rules for a split's side: at a point center only, and everywhere with raised rows.
void remembered_splits(const std::string &b) {
    const int networks = b == "lean" ? 20 : kNetworks; // lean is slower
    NnVerifyOptions point = aux_options(), raised = point;
    raised.remember_point_splits_only = false;
    const Runs at_points = aux_runs(point, networks), everywhere = aux_runs(raised, networks);
    check(at_points.wrong == 0, b + ": no instance with unsafe inputs is unsat");
    check(everywhere.wrong == 0, b + ": nor with every split remembered, its rows raised");
    check(at_points.children != everywhere.children, b + ": the rules differ on some instance");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { remembered_splits(b); });
    // Phase 2's slopes, backward bound, dual certificate, look-ahead and chord rows: none unsat
    NnVerifyOptions phase2 = aux_options();
    phase2.bounding_method = "zonotope-alpha";
    phase2.backward_bound = true;
    phase2.dual_certificate = true;
    phase2.neuron_split_heuristic = "fsb";
    phase2.relu_constraint_faces = "triangle";
    const int wrong2 = aux_runs(phase2).wrong;
    phase2.alpha_method = "crown";
    phase2.optimize_gap = 0.5;
    const int wrong3 = aux_runs(phase2).wrong;
    std::cout << "phase 2, alpha-CROWN within a gap of 0.5: " << wrong3 << " wrong\n";
    check(wrong3 == 0, "alpha-CROWN within optimize_gap is sound");
    std::cout << "phase 2: " << wrong2 << " wrong of " << kNetworks << "\n";
    check(wrong2 == 0, "zonotope-alpha, the backward bound, the dual certificate, fsb and the "
                       "chord rows are sound");
    return test::finish("neuralNetwork verify witness");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

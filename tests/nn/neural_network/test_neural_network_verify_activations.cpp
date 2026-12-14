// test_neural_network_verify_activations - verify of networks with the activations beyond ReLU
//
// Property: a verdict agrees with the dense samples of the input box: unsat (verified) if no sample
// is unsafe, and a counterexample of sat is a point of the box whose output is unsafe

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/verify.m
// PROPERTY: nn/@neuralNetwork/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kSamples = 4000;

/// A network, its property (the box) and the first output of the samples of the box.
struct Instance {
    NeuralNetwork net;
    NnProperty property;
    std::vector<double> ys; ///< the first output of the samples
};

/// A random network 3 - 6 - 2 with the activation after the hidden layer, and the samples of the
/// box [-0.3, 0.4] x [-0.2, 0.3] x [0.1, 0.6].
Instance aux_instance(Activation act, Rng &rng) {
    // 1. random weights and biases
    std::vector<double> W1(6 * 3), b1(6), W2(2 * 6), b2(2);
    rng.normal(W1.data(), W1.size(), 0.6);
    rng.normal(b1.data(), b1.size(), 0.3);
    rng.normal(W2.data(), W2.size(), 0.6);
    rng.normal(b2.data(), b2.size(), 0.3);
    Instance in{NeuralNetwork(cora::nn::detail::Pairs{},
                              {{Tensor::from_data(W1, {6, 3}), Tensor::from_data(b1, {6})},
                               {Tensor::from_data(W2, {2, 6}), Tensor::from_data(b2, {2})}},
                              {act, Activation::identity}),
                {},
                {}};
    // 2. the box of the property
    in.property.lo = Tensor::from_data({-0.3, -0.2, 0.1}, {1, 3});
    in.property.hi = Tensor::from_data({0.4, 0.3, 0.6}, {1, 3});
    in.property.poly_case = {0};
    // 3. uniform samples of the box, their first output
    std::vector<double> u(std::size_t(kSamples) * 3);
    rng.uniform(u.data(), u.size(), 0.0, 1.0);
    const std::vector<double> lo{-0.3, -0.2, 0.1}, width{0.7, 0.5, 0.5};
    for (std::size_t k = 0; k < u.size(); ++k) {
        u[k] = lo[k % 3] + width[k % 3] * u[k];
    }
    const std::vector<double> y = in.net.evaluate(Tensor::from_data(u, {kSamples, 3})).data();
    for (int s = 0; s < kSamples; ++s) {
        in.ys.push_back(y[std::size_t(s) * 2]);
    }
    return in;
}

/// The verdict of y_1 <= t as the unsafe set, checked against the samples; true if it decided.
bool aux_verdict(const Instance &in, double t, const NnVerifyOptions &options, const std::string &w,
                 double timeout = 1.0) {
    NnProperty property = in.property;
    property.A = Tensor::from_data({1.0, 0.0}, {1, 1, 2});
    property.b = Tensor::from_data({t}, {1, 1});
    const NnVerifyResult r = in.net.verify(property, timeout, options);
    const bool sampled = *std::min_element(in.ys.begin(), in.ys.end()) <= t;
    if (r.status == "unsat") {
        check(!sampled, w + ": unsat, but a sample is unsafe");
    }
    if (r.status == "sat") {
        check(r.x.size() == 3, w + ": a counterexample of the input's dimension");
        if (r.x.size() == 3) {
            const std::vector<double> lo{-0.3, -0.2, 0.1}, hi{0.4, 0.3, 0.6};
            bool inside = true;
            for (std::size_t d = 0; d < 3; ++d) {
                inside = inside && r.x[d] >= lo[d] && r.x[d] <= hi[d];
            }
            check(inside, w + ": the counterexample lies in the box");
            check(in.net.evaluate(Tensor::from_data(r.x, {1, 3})).data()[0] <= t,
                  w + ": the counterexample's output is unsafe");
        }
    }
    return r.status != "unknown";
}

/// Every activation beyond ReLU, with the heuristics that read the gradient of the output radius.
void verdicts_agree_with_samples() {
    Rng rng(11);
    int decided = 0, total = 0;
    for (const Activation act :
         {Activation::square, Activation::exp, Activation::cos, Activation::sin, Activation::cube,
          Activation::reciprocal, Activation::sign, Activation::inverse}) {
        const Instance in = aux_instance(act, rng);
        const double lo = *std::min_element(in.ys.begin(), in.ys.end()),
                     hi = *std::max_element(in.ys.begin(), in.ys.end());
        for (const std::string heuristic : {"least-unstable-gradient", "zono-norm-gradient"}) {
            NnVerifyOptions options = cora_vnncomp_options("property");
            options.num_init_gens = 1; // fewer generators than inputs: the heuristic picks
            options.input_generator_heuristic = heuristic;
            // a bound below every sample, and one in the middle of their range
            for (const double t : {lo - 2.0 * (hi - lo), 0.5 * (lo + hi)}) {
                ++total;
                decided += aux_verdict(in, t, options,
                                       "activation " + std::to_string(static_cast<int>(act)) +
                                           ", " + heuristic + ", t = " + std::to_string(t))
                               ? 1
                               : 0;
            }
        }
    }
    check(decided * 10 >= total * 8, "verify decides at least 80% of the instances");
}

/// Bounds just below the range of the samples: no cheap check decides them, so the branch and bound
/// runs, and with fewer generators than inputs its heuristic reads the interval gradient; on a
/// loaded machine every instance may stay open, so only the decided verdicts are checked.
void tight_bounds_agree_with_samples() {
    Rng rng(13);
    int decided = 0, total = 0;
    // the activations whose slope the interval gradient differentiates
    for (const Activation act :
         {Activation::square, Activation::sigmoid, Activation::tanh, Activation::cos,
          Activation::sin, Activation::sign, Activation::exp, Activation::floor}) {
        const Instance in = aux_instance(act, rng);
        const double lo = *std::min_element(in.ys.begin(), in.ys.end()),
                     hi = *std::max_element(in.ys.begin(), in.ys.end());
        // fewer generators than inputs: the heuristic reads the gradient
        NnVerifyOptions options = cora_vnncomp_options("property");
        options.num_init_gens = 1;
        options.input_generator_heuristic = "least-unstable-gradient";
        for (const double margin : {0.01, 0.2}) {
            ++total;
            decided += aux_verdict(in, lo - margin * (hi - lo), options,
                                   "activation " + std::to_string(static_cast<int>(act)) +
                                       ", margin " + std::to_string(margin),
                                   0.1)
                           ? 1
                           : 0;
        }
    }
    // a short budget reaches the branch and bound; only decided verdicts are checked (load)
    std::printf("tight instances decided: %d of %d\n", decided, total);
}

/// An activation that the verification has no relaxation for is refused.
void refused_activation() {
    Rng rng(12);
    const Instance in = aux_instance(Activation::softplus, rng);
    NnProperty property = in.property;
    property.A = Tensor::from_data({1.0, 0.0}, {1, 1, 2});
    property.b = Tensor::from_data({0.0}, {1, 1});
    check(test::raises([&] { in.net.verify(property, 10.0, cora_vnncomp_options("property")); },
                       Error::not_supported),
          "verify: softplus is not supported");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    verdicts_agree_with_samples();
    tight_bounds_agree_with_samples();
    refused_activation();
    return test::finish("neuralNetwork verify activations");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

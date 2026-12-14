// test_neural_network_verify_switches - the switches of the latent-space verifier and of Phase 2
//
// Property: whatever the switch (queue order, falsification, neuron splits and their position, the
// refinement, the ReLU rows' faces, the order of the ReLU splits), a verdict agrees with the dense
// samples of the input box: unsat if no sample is unsafe, and a counterexample of sat is a point
// of the box whose output is unsafe. The queue's order "back" belongs to the naive zonotope
// bounding and is refused by the latent-space one.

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
#include "nn/neural_network/private/priv_verify.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kSamples = 3000;

/// A random ReLU network 3 - 8 - 8 - 2 on the box [-0.4, 0.4]^3 and the first output of samples.
struct Instance {
    NeuralNetwork net;
    NnProperty property;
    std::vector<double> ys; ///< the first output of the samples
};

Instance aux_instance(Rng &rng) {
    // 1. random weights and biases
    const std::vector<int64_t> sizes{3, 8, 8, 2};
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        std::vector<double> W(static_cast<std::size_t>(sizes[k + 1] * sizes[k])),
            b(static_cast<std::size_t>(sizes[k + 1]));
        rng.normal(W.data(), W.size(), 1.0 / std::sqrt(double(sizes[k])));
        rng.normal(b.data(), b.size(), 0.3);
        layers.push_back(
            {Tensor::from_data(W, {sizes[k + 1], sizes[k]}), Tensor::from_data(b, {sizes[k + 1]})});
        acts.push_back(k + 2 < sizes.size() ? Activation::relu : Activation::identity);
    }
    Instance in{NeuralNetwork(cora::nn::detail::Pairs{}, layers, acts), {}, {}};
    // 2. the box, and the samples' outputs
    in.property.lo = Tensor::from_data({-1.0, -1.0, -1.0}, {1, 3});
    in.property.hi = Tensor::from_data({1.0, 1.0, 1.0}, {1, 3});
    in.property.poly_case = {0};
    std::vector<double> u(std::size_t(kSamples) * 3);
    rng.uniform(u.data(), u.size(), -1.0, 1.0);
    const std::vector<double> y = in.net.evaluate(Tensor::from_data(u, {kSamples, 3})).data();
    for (int s = 0; s < kSamples; ++s) {
        in.ys.push_back(y[std::size_t(s) * 2]);
    }
    return in;
}

/// The verdict of y_1 <= t as the unsafe set, checked against the samples; true if it decided.
bool aux_verdict(const Instance &in, double t, const NnVerifyOptions &options, const std::string &w,
                 double timeout = 2.0) {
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
            bool inside = true;
            for (std::size_t d = 0; d < 3; ++d) {
                inside = inside && r.x[d] >= -1.0 && r.x[d] <= 1.0;
            }
            check(inside, w + ": the counterexample lies in the box");
            check(in.net.evaluate(Tensor::from_data(r.x, {1, 3})).data()[0] <= t,
                  w + ": the counterexample's output is unsafe");
        }
    }
    return r.status != "unknown";
}

/// A named switch setting and the margin below the samples' range of its unsat bound.
struct Strategy {
    std::string name;
    NnVerifyOptions options;
    double timeout; ///< seconds: a tiny budget leaves a hard instance open
    double margin;  ///< of the range: the relu-bab decides a wide one, the latent space a tight one
};

/// The switch settings of the latent-space verifier and Phase 2, each on the preset.
std::vector<Strategy> aux_strategies() {
    std::vector<Strategy> s;
    const NnVerifyOptions base = cora_vnncomp_options("property");
    const auto add = [&](const std::string &name, auto change) {
        NnVerifyOptions o = base;
        change(o);
        s.push_back({name, o, 2.0, 0.02});
    };
    add("append, half-half", [](NnVerifyOptions &o) {
        o.verify_enqueue_type = "append";
        o.verify_dequeue_type = "half-half";
    });
    // the bounding first, so that the branch and bound's own falsification finds the witness
    for (const std::string method : {"zonotack", "center", "fgsm"}) {
        add(method + " falsification", [&](NnVerifyOptions &o) {
            o.bab_falsification_method = method;
            o.falsification_order = "bound-first";
        });
    }
    add("neuron splits at zero", [](NnVerifyOptions &o) {
        o.neuron_split_heuristic = "least-unstable";
        o.num_neuron_splits = 2;
        o.num_splits = 5;
    });
    add("neuron splits in the middle", [](NnVerifyOptions &o) {
        o.neuron_split_heuristic = "least-unstable";
        o.num_neuron_splits = 2;
        o.neuron_split_position = "middle";
        o.num_splits = 4;
    });
    add("ReLU rows, triangle faces", [](NnVerifyOptions &o) {
        o.num_relu_constraints = 6;
        o.relu_constraint_faces = "triangle";
    });
    add("the dual certificate", [](NnVerifyOptions &o) { o.dual_certificate = true; });
    // Phase 2: the ReLU-split branch and bound and its bounds
    const NnVerifyOptions phase2 = vnncomp_options("property");
    const auto relu = [&](const std::string &name, auto change, double timeout = 20.0) {
        NnVerifyOptions o = phase2;
        o.refinement_method = "relu-bab";
        change(o);
        s.push_back({name, o, timeout, 0.045});
    };
    relu("relu-bab by the errors", [](NnVerifyOptions &o) { o.relu_bab_order = "error"; });
    relu("relu-bab by the outputs, with the root's slopes", [](NnVerifyOptions &o) {
        o.relu_bab_alpha_iterations = 3;
        o.relu_bab_crown_rounds = 2;
        o.crown_product_steps = 2;
    });
    relu(
        "relu-bab with a tiny frontier", [](NnVerifyOptions &o) { o.relu_bab_frontier_bytes = 1; },
        0.3);
    relu(
        "relu-bab with a tiny root", [](NnVerifyOptions &o) { o.relu_bab_memory_budget = 1000; },
        0.3);
    return s;
}

/// Each switch's verdicts agree with the samples, on a bound of the range and below it.
void verdicts_agree_with_samples() {
    Rng rng(21);
    const Instance in = aux_instance(rng);
    const double lo = *std::min_element(in.ys.begin(), in.ys.end()),
                 hi = *std::max_element(in.ys.begin(), in.ys.end());
    int decided = 0, total = 0;
    for (const Strategy &st : aux_strategies()) {
        for (const double t :
             {lo - st.margin * (hi - lo), lo + 0.05 * (hi - lo), 0.5 * (lo + hi)}) {
            ++total;
            decided +=
                aux_verdict(in, t, st.options, st.name + ", t = " + std::to_string(t), st.timeout)
                    ? 1
                    : 0;
        }
    }
    check(decided * 10 >= total * 8, "verify decides at least 80% of the instances");
}

/// An out of memory in a batch backs off (fewer ReLU rows, then half the batch): the verdict holds.
void out_of_memory_backs_off() {
    Rng rng(23);
    const Instance in = aux_instance(rng);
    const double lo = *std::min_element(in.ys.begin(), in.ys.end()),
                 hi = *std::max_element(in.ys.begin(), in.ys.end());
    NnVerifyOptions options = cora_vnncomp_options("property");
    options.num_relu_constraints = 6;
    int decided = 0;
    for (const int64_t count : {1, 2, 3}) {
        priv_inject_oom("zonotack_batch", 0, count);
        decided += aux_verdict(in, lo - 0.3 * (hi - lo), options,
                               "out of memory " + std::to_string(count) + " times")
                       ? 1
                       : 0;
        priv_inject_oom("zonotack_batch", 0, 0);
    }
    check(decided >= 2, "verify decides after backing off");
}

/// The queue's order "back" is the naive bounding's: the latent-space one refuses it.
void refused_dequeue() {
    Rng rng(22);
    const Instance in = aux_instance(rng);
    NnVerifyOptions options = cora_vnncomp_options("property");
    NnProperty property = in.property;
    property.A = Tensor::from_data({1.0, 0.0}, {1, 1, 2});
    property.b = Tensor::from_data({-100.0}, {1, 1});
    options.verify_dequeue_type = "back";
    check(test::raises([&] { in.net.verify(property, 2.0, options); }, Error::wrong_field_value),
          "verify: the dequeue 'back' of the latent-space bounding");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    verdicts_agree_with_samples();
    out_of_memory_backs_off();
    refused_dequeue();
    return test::finish("neuralNetwork verify switches");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

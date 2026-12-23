// test_neural_network_verify_switches - the switches of the latent-space verifier and of Phase 2
//
// Property: whatever the switch (queue order, falsification, neuron splits and their position, the
// refinement, the ReLU rows' faces, the order of the ReLU splits), a verdict agrees with the dense
// samples of the input box: unsat if no sample is unsafe, and a counterexample of sat is a point
// of the box whose output is unsafe. The queue's order "back" belongs to the naive zonotope
// bounding and is refused by the latent-space one.
//
// The heuristics only choose what to split: any scores in their place (random, constant, NaN,
// infinite, reversed) give verdicts that agree with the samples and with each other. Their scores
// repeat, a neuron that is stable or was split before is no candidate, and the choice among ties,
// NaN and infinite scores is a valid index.

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/verify.m
// PROPERTY: nn/@neuralNetwork/verify.m
// PROPERTY: coracpp/neuralNetwork/split_memory
// PROPERTY: coracpp/neuralNetwork/verify_split_heuristics
// PROPERTY: coracpp/neuralNetwork/verify_registry

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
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


// The heuristics ----------------------------------------------------------------------------------

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

/// Whether two results have the same bits (NaN equals itself).
bool aux_same_bits(const Tensor &a, const Tensor &b) {
    const std::vector<double> x = a.data(), y = b.data();
    return a.shape() == b.shape() &&
           (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(double)) == 0);
}

/// Every built-in heuristic on random and degenerate bounds: the scores repeat, and exactly the
/// neurons that are stable or were split before score -inf.
void heuristic_scores() {
    Rng rng(4);
    const int64_t B = 3, n = 9;
    for (int draw = 0; draw < 20; ++draw) {
        std::vector<double> l, u, er, sens, grad;
        for (int64_t i = 0; i < B * n; ++i) {
            // unstable, stable on either side, a bound at 0, and a point range
            const double a = rng.uniform(0.1, 2.0), b = rng.uniform(0.1, 2.0);
            const int64_t kind = i % 6;
            l.push_back(kind == 1 ? a : (kind == 2 ? -a - b : (kind == 3 || kind == 4 ? 0.0 : -a)));
            u.push_back(kind == 1 ? a + b : (kind == 2 ? -a : (kind == 4 ? 0.0 : b)));
            er.push_back(rng.uniform(0.0, 1.0));
            sens.push_back(i % 5 == 0 ? 0.0 : rng.uniform(0.0, 1.0));
            grad.push_back(i % 7 == 0 ? 0.0 : rng.uniform(-1.0, 1.0));
        }
        const auto rows = [&](const std::vector<double> &v) {
            return Tensor::from_data(v, {B, n});
        };
        const HeuristicInputs in{rows(l), rows(u), rows(er), rows(sens), rows(grad)};
        // two splits before each row: neurons of this layer (ids from 10) and of another
        std::vector<double> before;
        for (int64_t i = 0; i < B; ++i) {
            before.push_back(-double(10 + (draw + i) % n));
            before.push_back(3.0);
        }
        const Tensor splits = Tensor::from_data(before, {B, 2});
        for (const std::string &name : heuristic_names()) {
            const std::string what = "the heuristic " + name + ", draw " + std::to_string(draw);
            const Tensor s = priv_compute_heuristic(name, in, splits, 10, true);
            check(aux_same_bits(s, priv_compute_heuristic(name, in, splits, 10, true)),
                  what + ": the scores repeat");
            const std::vector<double> v = s.data();
            bool right = v.size() == std::size_t(B * n);
            for (std::size_t i = 0; right && i < v.size(); ++i) {
                const bool split =
                    -before[i / std::size_t(n) * 2] == double(10 + i % std::size_t(n));
                const bool candidate = l[i] < 0.0 && u[i] > 0.0 && !split;
                right = candidate ? std::isfinite(v[i]) : v[i] == -kInf;
            }
            check(right, what + ": the candidates are the unstable neurons not split before");
        }
    }
}

/// The input split heuristics on ties, NaN and infinite bounds: an index of each row, repeated.
void input_split_choices() {
    Rng rng(5);
    const Instance in = aux_instance(rng);
    NnProperty property = in.property;
    property.A = Tensor::from_data({1.0, 0.0}, {1, 1, 2});
    property.b = Tensor::from_data({0.0}, {1, 1});
    NnProblem problem(in.net, property, NnVerifyOptions(), ConfirmFn{});
    // ties, a point, one wide input, infinite and NaN bounds
    const Tensor lo = Tensor::from_data({-1.0, -1.0, -1.0, 0.5, 0.5, 0.5, 0.0, -1.0, 0.0, -kInf,
                                         -1.0, -1.0, kNaN, -1.0, -1.0, kNaN, kNaN, kNaN},
                                        {6, 3});
    const Tensor hi = Tensor::from_data({1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.0, 1.0, 0.0, kInf, 1.0,
                                         1.0, kNaN, 1.0, 1.0, kNaN, kNaN, kNaN},
                                        {6, 3});
    const Tensor cases = lo.zeros_like({6});
    for (const std::string &name : input_split_heuristic_names()) {
        const InputSplitHeuristic &h = priv_input_split_heuristic(name);
        const std::vector<int64_t> dims = h(problem, lo, hi, cases);
        bool valid = dims.size() == 6;
        for (const int64_t d : dims) {
            valid = valid && d >= 0 && d < 3;
        }
        check(valid, name + ": a dimension of the input for every interval");
        check(dims == h(problem, lo, hi, cases), name + ": the choice repeats");
        check(!valid || dims[2] == 1, name + ": the only wide dimension");
    }
}

/// Any scores in place of the heuristics' choose splits of the same sound search: no verdict
/// contradicts the samples, and none another heuristic's.
void arbitrary_choices() {
    // the scores as functions of the bounds: some of them change from call to call
    using Score = std::function<Tensor(const HeuristicInputs &)>;
    Rng draws(6);
    std::vector<std::pair<std::string, Score>> scores;
    const auto filled = [](double v) {
        return [v](const HeuristicInputs &in) { return in.l.full_like(in.l.shape(), v); };
    };
    scores.emplace_back("random", [&](const HeuristicInputs &in) {
        std::vector<double> v(std::size_t(in.l.numel()));
        draws.uniform(v.data(), v.size(), -1.0, 1.0);
        return Tensor::like(in.l, v, in.l.shape());
    });
    // a fifth each of NaN, +inf and -inf
    scores.emplace_back("random with NaN and infinite", [&](const HeuristicInputs &in) {
        std::vector<double> v(std::size_t(in.l.numel()));
        draws.uniform(v.data(), v.size(), 0.0, 1.0);
        for (double &x : v) {
            x = x < 0.2 ? kNaN : (x < 0.4 ? kInf : (x < 0.6 ? -kInf : x));
        }
        return Tensor::like(in.l, v, in.l.shape());
    });
    // one score for every neuron, and the order of the widths reversed
    scores.emplace_back("ties", filled(1.0));
    scores.emplace_back("NaN", filled(kNaN));
    scores.emplace_back("+inf", filled(kInf));
    scores.emplace_back("-inf", filled(-kInf));
    scores.emplace_back("narrowest", [](const HeuristicInputs &in) { return in.l - in.u; });
    for (const auto &[name, score] : scores) {
        register_heuristic("test " + name, {score, false, false});
    }
    // a random dimension of the input for the zonotope bounding
    register_input_split_heuristic(
        "test random", [&](NnProblem &, const Tensor &lo, const Tensor &, const Tensor &) {
            std::vector<int64_t> dims;
            dims.reserve(std::size_t(lo.shape()[0]));
            for (int64_t i = 0; i < lo.shape()[0]; ++i) {
                dims.push_back(int64_t(draws.uniform(0.0, 3.0)));
            }
            return dims;
        });

    Rng rng(7);
    int decided = 0, total = 0;
    for (int seed = 0; seed < 3; ++seed) {
        const Instance in = aux_instance(rng);
        // unsafe sets below the samples, just below them, and with some of them
        const auto [least, most] = std::minmax_element(in.ys.begin(), in.ys.end());
        const double lo = *least, range = *most - *least;
        for (const double t : {lo - 0.3 * range, lo - 0.02 * range, lo + 0.02 * range}) {
            const std::string at = " on " + std::to_string(seed) + ", t = " + std::to_string(t);
            int sat = 0, unsat = 0;
            const auto run = [&](const NnVerifyOptions &o, const std::string &name) {
                // the verdict of y_1 <= t, counted and held against the samples
                NnProperty property = in.property;
                property.A = Tensor::from_data({1.0, 0.0}, {1, 1, 2});
                property.b = Tensor::from_data({t}, {1, 1});
                const std::string status = in.net.verify(property, 0.5, o).status;
                sat += status == "sat" ? 1 : 0;
                unsat += status == "unsat" ? 1 : 0;
                ++total;
                decided += status != "unknown" ? 1 : 0;
                check(status != "unsat" || lo > t, name + at + ": unsat, but a sample is unsafe");
            };
            // the splits of neurons, inputs and generators and the ReLU rows by the scores
            for (const auto &[name, score] : scores) {
                for (const bool naive : {false, true}) {
                    NnVerifyOptions o = cora_vnncomp_options("property");
                    o.falsification_order = "bound-first";
                    o.neuron_split_heuristic = o.input_split_heuristic = "test " + name;
                    o.input_generator_heuristic = o.relu_constraint_heuristic = "test " + name;
                    o.num_neuron_splits = 1;
                    o.num_dimensions = 1;
                    o.num_relu_constraints = 4;
                    if (naive) {
                        o.refinement_method = "naive";
                    }
                    run(o, name + (naive ? " naive" : ""));
                }
            }
            // the zonotope bounding's splits, and the built-in choice
            NnVerifyOptions o;
            o.falsification_order = "bound-first";
            o.bounding_method = "zonotope";
            o.input_split_heuristic = "test random";
            run(o, "random dimensions");
            run(cora_vnncomp_options("property"), "the preset");
            check(sat == 0 || unsat == 0, "no two heuristics contradict each other" + at);
        }
    }
    std::cout << "arbitrary choices: " << decided << " of " << total << " runs decide\n";
    check(decided * 4 >= total, "at least a quarter of the runs decide");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    verdicts_agree_with_samples();
    out_of_memory_backs_off();
    refused_dequeue();
    heuristic_scores();
    input_split_choices();
    arbitrary_choices();
    return test::finish("neuralNetwork verify switches");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

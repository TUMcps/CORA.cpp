// explain - a minimal abductive explanation of a classification, and the fast gradient sign attack
//
// The features of the input that can be freed (given the noise radius epsilon) while the class
// stays: the network gets a layer of the logit differences to the label and goes to its normal
// form; the inputs are tried in an order (the least sensitive first); a feature is freed for good
// if the network on the input's interval with the freed features moved (as a zonotope) has every
// logit difference at most 0 (a regression network: an output radius at most the threshold).
// "abstract+refine" first tries reduced networks (compute_reduced_network at the rates of
// refine_steps, then the original network) and refines them while no counterexample of the fast
// gradient sign method is found. A feature is a pixel (freed in all channels at once) if the input
// size is given. The attack moves only the freed features and uses the one-hot label
// (docs/cora-differences.md). Raises Error::dimension_mismatch for sizes that do not fit the
// network, Error::wrong_value for a label, method or option out of its range, and
// Error::not_supported for refinement by sensitivity.
//
// Syntax:
//           e = nn.explain(x, label, epsilon);
//           e = nn.explain(x, label, epsilon, options);
//           z = nn.compute_fgsm_attack(x, t, epsilon);
//           z = nn.compute_fgsm_attack(x, t, epsilon, mask);
//
// Inputs:
//           nn - the network, a chain of dense layers or convolutions
//           x - the point (in) for explain, the points (B, in) for the attack
//           label - the class (0-based)
//           epsilon - the noise radius, or the step of the attack
//           options - the ExplainOptions: method, order, refinement, threshold, timeout; optional
//           t - the targets of the attack (B, out)
//           mask - 1 for the features that move and 0 for those that stay, one entry per input
//             (in), default all move
//
// Outputs:
//           e - the freed features, the order tried, the seconds per feature
//           z - the attacked points (B, in)
//
// See also: cora/nn/neural_network/neural_network.h, reduce_network.cpp, network_forms.cpp
//
// References:
//    [1] S. Bassan et al. "Explaining, Fast and Slow: Abstraction and Refinement of Provable
//        Explanations", ICML 2025.
//    [2] I. J. Goodfellow, J. Shlens, C. Szegedy. "Explaining and harnessing adversarial
//        examples", ICLR 2015.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: nn/@neuralNetwork/explain.m
// CORA: nn/@neuralNetwork/computeFGSMAttack.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/explain_options.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/neural_network/options/reduce_options.h"
#include "cora/nn/neural_network/reduced_network.h"
#include "cora/nn/neural_network/verify.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_verify.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The features ------------------------------------------------------------------------------------

/// The input features of the pixels (every channel of a pixel), or the features themselves.
std::vector<int64_t> aux_features(const std::vector<int64_t> &pixels,
                                  const std::vector<int64_t> &input_size) {
    if (input_size.empty()) {
        return pixels;
    }
    const int64_t hw = input_size[1] * input_size[2];
    std::vector<int64_t> features;
    for (int64_t c = 0; c < input_size[0]; ++c) {
        for (const int64_t p : pixels) {
            features.push_back(c * hw + p);
        }
    }
    return features;
}

/// The interval of x with the features in free_features moved by +- epsilon, as a zonotope.
CORA_FROM_NUMBERS Zonotope aux_input_set(const Tensor &x, double epsilon,
                                         const std::vector<int64_t> &free_features) {
    const int64_t n = x.numel(), h = int64_t(free_features.size());
    std::vector<double> G(std::size_t(h * n), 0.0);
    for (int64_t k = 0; k < h; ++k) {
        G[std::size_t(k * n + free_features[std::size_t(k)])] = epsilon;
    }
    return Zonotope(x, Tensor::from_data(G, {h, n}));
}


// The specification -------------------------------------------------------------------------------

/// Whether the output set meets the specification: a classifier's logit differences are at most 0,
/// a regression network's output interval has the radius at most delta.
bool aux_check_specs(const Zonotope &Y, double delta) {
    const Interval box = Y.interval();
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    if (hi.size() == 1) {
        return (hi[0] - lo[0]) / 2.0 <= delta;
    }
    return std::all_of(hi.begin(), hi.end(), [](double v) { return v <= 0.0; });
}

/// Whether the points of the network show a violation (a classifier's logit difference above 0;
/// a regression network has none to find).
bool aux_violated(const Tensor &y) {
    const std::vector<double> v = y.data();
    return v.size() > 1 &&
           std::any_of(v.begin(), v.end(), [](double value) { return value > 0.0; });
}


// The abstract network ----------------------------------------------------------------------------

/// The abstract network of abstract+refine: the network, its reduction rate, and the output set.
struct Abstract {
    NeuralNetwork net;
    double rate;
    Zonotope Y;
};

/// Whether every layer of the network has a neuron (a reduction can merge a whole layer away).
bool aux_has_neurons(const NeuralNetwork &net) {
    return std::all_of(net.pairs().layers.begin(), net.pairs().layers.end(),
                       [](const Layer &l) { return l.outputs() > 0; });
}

/// The network at the reduction rate: the reduced network, or the network itself at rate 1.
Abstract aux_abstract(const NeuralNetwork &nn, const Zonotope &X, double rate,
                      const ExplainOptions &o) {
    NnOptions nno;
    nno.poly_method = PolyMethod::regression;
    if (rate >= 1.0) {
        return {nn, 1.0, nn.evaluate(X, nno)};
    }
    ReduceOptions ro;
    ro.dynamic_buckets = o.bucket_type == "dynamic";
    ro.reduction_rate = {rate};
    ro.seed = o.seed;
    ReducedNetwork R = nn.compute_reduced_network(X, ro);
    return {R.net, rate, R.output};
}


// The steps of explain ----------------------------------------------------------------------------

/// What the freeing of the features reads: the network on sets and the arguments of explain.
struct Freeing {
    const NeuralNetwork &nn;
    const Tensor &x;
    int64_t label, inputs, classes;
    double epsilon;
    const std::vector<double> &steps;
    const ExplainOptions &o;
};

/// The reduction rates: 0.1, 0.2, ..., 1 unless given.
std::vector<double> aux_rates(const std::vector<double> &given) {
    std::vector<double> steps = given;
    for (int k = 1; steps.empty() && k <= 10; ++k) {
        steps.push_back(double(k) / 10.0);
    }
    return steps;
}

/// The network with the logit differences to the label as its output (a classifier), in normal
/// form with dense layers only: sets go through dense layers, a convolution becomes its matrix.
CORA_FROM_NUMBERS NeuralNetwork aux_set_network(const NeuralNetwork &self, int64_t label) {
    const int64_t m = self.output_dim();
    NeuralNetwork nn = self;
    if (m > 1) {
        std::vector<double> W(std::size_t(m * m), 0.0);
        for (int64_t i = 0; i < m; ++i) {
            W[std::size_t(i * m + i)] = 1.0;
        }
        for (int64_t i = 0; i < m; ++i) {
            W[std::size_t(i * m + label)] -= 1.0;
        }
        std::vector<Layer> layers = self.pairs().layers;
        std::vector<Activation> activations = self.pairs().activations;
        layers.push_back(Linear(Tensor::from_data(W, {m, m}), Tensor::zeros({m})));
        activations.push_back(Activation::identity);
        nn = NeuralNetwork(detail::Pairs{}, layers, activations);
    }
    nn = nn.normal_form();
    // a convolution becomes its matrix
    if (!nn.is_dense()) {
        std::vector<Layer> dense;
        for (const Layer &layer : nn.pairs().layers) {
            dense.push_back(Layer{layer.dense(), layer.b});
        }
        nn = NeuralNetwork(detail::Pairs{}, dense, nn.pairs().activations);
    }
    return nn;
}

/// Whether all features can be freed at once; then they are, in no time.
bool aux_free_all(const Freeing &f, Explanation &out) {
    out.times.assign(out.feat_order.size(), std::numeric_limits<double>::quiet_NaN());
    NnOptions nno;
    nno.poly_method = PolyMethod::regression;
    const Zonotope all =
        aux_input_set(f.x, f.epsilon, aux_features(out.feat_order, f.o.input_size));
    if (!aux_check_specs(f.nn.evaluate(all, nno), f.o.output_threshold)) {
        return false;
    }
    out.freed = out.feat_order;
    out.times.assign(out.feat_order.size(), 0.0);
    return true;
}

/// The next reduction rate after a failed one, or none if the feature is given up on at the
/// original network: the next of the ladder ("all"), or a random one between this and 1.
std::optional<double> aux_next_rate(double old, const Freeing &f, Rng &rng) {
    if (old >= 1.0) {
        return std::nullopt;
    }
    if (f.o.refine_method == "all") {
        if (old >= f.steps.back()) {
            return std::nullopt;
        }
        return *std::find_if(f.steps.begin(), f.steps.end(), [&](double r) { return r > old; });
    }
    double u = 0.0;
    rng.uniform(&u, 1, 0.0, 1.0);
    return 1.0 - (1.0 - old) * u;
}

/// Whether the features can be freed on abstract networks that are refined until the output set
/// meets the specification, a counterexample holds on the original network, or none is left.
CORA_FROM_NUMBERS bool aux_verified_by_refinement(const Freeing &f, const Zonotope &X,
                                                  const std::vector<int64_t> &features,
                                                  std::optional<Abstract> &abstract, Rng &rng) {
    // an abstract network at the current rate (the first rate at the start)
    abstract = aux_abstract(f.nn, X, abstract ? abstract->rate : f.steps.front(), f.o);
    // the mask of the freed features, and the one-hot class to attack
    std::vector<double> mask(std::size_t(f.inputs), 0.0), hot(std::size_t(f.classes), 0.0);
    for (const int64_t i : features) {
        mask[std::size_t(i)] = 1.0;
    }
    hot[std::size_t(f.classes > 1 ? f.label : 0)] = 1.0;
    while (true) {
        if (aux_check_specs(abstract->Y, f.o.output_threshold)) {
            return true;
        }
        // a counterexample of the abstract net that holds on the original one
        if (aux_has_neurons(abstract->net)) {
            const Tensor z = abstract->net.compute_fgsm_attack(
                f.x.reshape({1, f.inputs}), Tensor::from_data(hot, {1, f.classes}), f.epsilon,
                Tensor::from_data(mask, {f.inputs}));
            if (aux_violated(f.nn.evaluate(z))) {
                return false;
            }
        }
        // refine, or give up on the feature at the original network
        const std::optional<double> next = aux_next_rate(abstract->rate, f, rng);
        if (!next) {
            return false;
        }
        abstract = aux_abstract(f.nn, X, *next, f.o);
    }
}

/// Frees the features one by one, in order, as long as the output set meets the specification;
/// stops if the next feature would exceed the timeout.
void aux_free_one_by_one(const Freeing &f, Explanation &out) {
    NnOptions nno;
    nno.poly_method = PolyMethod::regression;
    std::optional<Abstract> abstract;
    Rng rng(f.o.seed);
    double total = 0.0;
    for (std::size_t i = 0; i < out.feat_order.size(); ++i) {
        const double started = now_seconds();
        std::vector<int64_t> trial = out.freed;
        trial.push_back(out.feat_order[i]);
        const std::vector<int64_t> features = aux_features(trial, f.o.input_size);
        const Zonotope X = aux_input_set(f.x, f.epsilon, features);
        const bool verified = f.o.method == "standard"
                                  ? aux_check_specs(f.nn.evaluate(X, nno), f.o.output_threshold)
                                  : aux_verified_by_refinement(f, X, features, abstract, rng);
        out.times[i] = now_seconds() - started;
        if (verified) {
            out.freed = trial;
        }
        // stop if the next feature would exceed the timeout
        total += out.times[i];
        if (double(i + 2) * total / double(i + 1) > f.o.timeout) {
            break;
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::compute_fgsm_attack are wrong.
void aux_check_inputs(const NeuralNetwork &self, const Tensor &x, const Tensor &t,
                      const Tensor &mask) {
    if (!(x.ndim() == 2 && t.ndim() == 2 && x.shape()[1] == self.input_dim() &&
          t.shape()[0] == x.shape()[0] && t.shape()[1] == self.output_dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the points are rows (B, " + std::to_string(self.input_dim()) +
                      ") and the targets (B, " + std::to_string(self.output_dim()) + "), got " +
                      shape_text(x.shape()) + " and " + shape_text(t.shape()));
    }
    if (!(!mask.defined() || mask.numel() == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, std::string("the mask has one entry per input"));
    }
}

/// Raises if the inputs of NeuralNetwork::explain are wrong.
void aux_check_inputs(const NeuralNetwork &self, const Tensor &x, int64_t label, int64_t m,
                      double epsilon, const ExplainOptions &o) {
    // the arguments
    if (!(x.ndim() == 1 && x.numel() == self.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "x has the network's " +
                                                 std::to_string(self.input_dim()) +
                                                 " inputs, got " + shape_text(x.shape()));
    }
    if (!(label >= 0 && (m == 1 || label < m))) {
        CORA_FAIL(Error::wrong_value, "the label must be a class below " + std::to_string(m));
    }
    // the radii, the methods and the sizes
    if (!(epsilon >= 0.0 && o.output_threshold >= 0.0 && o.timeout >= 0.0)) {
        CORA_FAIL(Error::wrong_value, std::string("epsilon, the threshold and timeout are >= 0"));
    }
    if (!(o.method == "standard" || o.method == "abstract+refine")) {
        CORA_FAIL(Error::wrong_value,
                  "the method is 'standard' or 'abstract+refine', got '" + o.method + "'");
    }
    if (!(o.refine_method == "all" || o.refine_method == "rand" ||
          o.refine_method == "sensitivity")) {
        CORA_FAIL(Error::wrong_value,
                  "the refine method is 'all' or 'rand', got '" + o.refine_method + "'");
    }
    if (!(o.refine_method != "sensitivity" || o.method == "standard")) {
        CORA_FAIL(Error::not_supported, std::string("refinement by sensitivity is not supported"));
    }
    // the buckets and the ladder of reduction rates
    if (!(o.bucket_type == "static" || o.bucket_type == "dynamic")) {
        CORA_FAIL(Error::wrong_value,
                  "the bucket type is 'static' or 'dynamic', got '" + o.bucket_type + "'");
    }
    const std::vector<double> steps = aux_rates(o.refine_steps);
    if (!(std::is_sorted(steps.begin(), steps.end()) && steps.front() > 0.0 &&
          steps.back() <= 1.0)) {
        CORA_FAIL(Error::wrong_value, std::string("refine_steps ascend within (0, 1]"));
    }
    if (!(o.input_size.empty() ||
          (o.input_size.size() == 3 &&
           o.input_size[0] * o.input_size[1] * o.input_size[2] == self.input_dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the input size (C, H, W) " + shape_text(o.input_size) +
                      " must have the network's " + std::to_string(self.input_dim()) + " inputs");
    }
    // the order's method (input_neuron_order has no checks of its own inside this call)
    if (!(!o.feat_order.empty() ||
          ((o.feat_order_method == "in-order" || o.feat_order_method == "snake" ||
            o.feat_order_method == "sensitivity") &&
           (o.feat_order_method != "snake" || !o.input_size.empty())))) {
        CORA_FAIL(Error::wrong_value, "the order is 'in-order', 'snake' (with the input size) or "
                                      "'sensitivity', got '" +
                                          o.feat_order_method + "'");
    }
    // the reduction takes ReLU, sigmoid and tanh
    if (!(o.method == "standard" || std::all_of(self.pairs().activations.begin(),
                                                self.pairs().activations.end(), [](Activation a) {
                                                    return a == Activation::relu ||
                                                           a == Activation::sigmoid ||
                                                           a == Activation::tanh ||
                                                           a == Activation::identity;
                                                }))) {
        CORA_FAIL(Error::not_supported,
                  std::string("abstract+refine needs ReLU, sigmoid or tanh activations"));
    }
}

/// The order of the features: the given one or by the method; raises if it lists a value that is no
/// pixel or lists none.
std::vector<int64_t> aux_feature_order(const NeuralNetwork &self, const NeuralNetwork &nn,
                                       const Tensor &x, const ExplainOptions &o) {
    const std::vector<int64_t> order =
        o.feat_order.empty() ? nn.input_neuron_order(o.feat_order_method, x, o.input_size)
                             : o.feat_order;
    const int64_t pixels =
        o.input_size.empty() ? self.input_dim() : o.input_size[1] * o.input_size[2];
    if (!(std::all_of(order.begin(), order.end(),
                      [&](int64_t f) { return f >= 0 && f < pixels; }))) {
        CORA_FAIL(Error::wrong_value,
                  "the feature order lists values below " + std::to_string(pixels));
    }
    if (!(!order.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("the feature order is empty"));
    }
    return order;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The fast gradient sign method -------------------------------------------------------------------

Tensor NeuralNetwork::compute_fgsm_attack(const Tensor &x, const Tensor &t, double epsilon,
                                          const Tensor &mask) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x, t, mask);
    }

    // 1. the gradient of the loss, whose derivative at the output is softmax(y) - t
    const Tensor grad = backprop(x, evaluate(x).softmax(1) - t);
    // 2. a step of the full radius along the gradient's sign (against it with a negative alpha)
    Tensor alpha = x.full_like(x.shape(), -epsilon);
    // 3. the mask applied to the step
    if (mask.defined()) {
        alpha = alpha.multiply(mask.reshape({1, input_dim()}));
    }
    // 4. the step
    return priv_sign_step(x, grad, alpha);
}


// The explanation ---------------------------------------------------------------------------------

CORA_FROM_NUMBERS Explanation NeuralNetwork::explain(const Tensor &x, int64_t label, double epsilon,
                                                     const ExplainOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x, label, output_dim(), epsilon, options);
    }

    // 1. the reduction rates: 0.1, 0.2, ..., 1 unless given
    const std::vector<double> steps = aux_rates(options.refine_steps);
    // 2. the logit differences to the label as the output of a classifier, in normal form
    const NeuralNetwork nn = aux_set_network(*this, label);
    // 3. the explanation
    Explanation out;
    // 4. the order of the features: given or by the method
    out.feat_order = aux_feature_order(*this, nn, x, options);
    // 5. the problem of freeing features
    const Freeing f{nn, x, label, input_dim(), output_dim(), epsilon, steps, options};
    // 6. done if all features can be freed at once
    if (aux_free_all(f, out)) {
        return out;
    }
    // 7. free the features one by one
    aux_free_one_by_one(f, out);
    // 8. the explanation
    return out;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

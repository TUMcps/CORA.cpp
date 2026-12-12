// priv_custom_backward - the set propagations with hand-written backward passes
//
// Two torch::autograd::Functions. The weights enter as one flat vector theta = [W_1, b_1, W_2, ...]
// (a differentiable concatenation of the network's tensors, so autograd routes theta's gradient to
// each W and b), the structure as a spec tensor of integers: the activations, the layer sizes and
// the options of the pass. forward rebuilds the network from theta and runs the propagation;
// backward calls NeuralNetwork::backprop_zonotope_batch or backprop_interval_batch with the
// weights' gradients and returns them in theta's layout. A gradient that does not reach an output
// is 0.
//
// Syntax:
//           ZonotopeBatch Y = evaluate_zonotope_batch_custom(nn, c, G, options, exact);
//
// See also: cora/nn/train/custom_backward.h, src/global/backend/torch.cpp (ExpmFunction)
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/backpropZonotopeBatch.m
// CORA: nn/@neuralNetwork/backpropIntervalBatch.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/train/custom_backward.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <torch/torch.h>
#include <utility>
#include <vector>

#include <cmath>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using torch::autograd::AutogradContext;
using torch::autograd::tensor_list;


// The spec ----------------------------------------------------------------------------------------

/// The structure of a dense chain and the options of a pass, as integers: [L, activations (L),
/// sizes (L + 1), exact, num_approx_err (-1: all), poly_method (0 bounds, 1 singh), order (0
/// sequential, 1 length)].
torch::Tensor aux_spec(const NeuralNetwork &nn, const ZonotopeBatchOptions &o, bool exact) {
    std::vector<int64_t> v{nn.num_layers()};
    for (const Activation a : nn.activations()) {
        v.push_back(int64_t(a));
    }
    for (const int64_t n : nn.num_neurons()) {
        v.push_back(n);
    }
    v.push_back(exact);
    v.push_back(std::isinf(o.num_approx_err) ? -1 : int64_t(o.num_approx_err));
    v.push_back(o.poly_method == "singh");
    v.push_back(o.approx_error_order == "length");
    return torch::tensor(v, torch::kLong);
}

/// The network of theta and the spec, and the options of the pass.
struct Rebuilt {
    NeuralNetwork net;
    ZonotopeBatchOptions options;
    bool exact;
    std::vector<int64_t> sizes;
};

Rebuilt aux_rebuild(const torch::Tensor &theta, const torch::Tensor &spec_tensor) {
    const auto spec = spec_tensor.accessor<int64_t, 1>();
    // the structure from the spec: the number of layers, then the sizes
    const int64_t L = spec[0];
    std::vector<Activation> acts;
    std::vector<int64_t> sizes;
    for (int64_t k = 0; k < L; ++k) {
        acts.push_back(Activation(spec[1 + k]));
    }
    for (int64_t k = 0; k <= L; ++k) {
        sizes.push_back(spec[1 + L + k]);
    }
    std::vector<NeuralNetwork::Layer> layers;
    int64_t at = 0;
    for (int64_t k = 0; k < L; ++k) {
        const int64_t in = sizes[size_t(k)], out = sizes[size_t(k) + 1];
        // the layer's weight and bias, from theta
        const torch::Tensor W = theta.narrow(0, at, out * in).view({out, in});
        const torch::Tensor b = theta.narrow(0, at + out * in, out);
        layers.push_back({from_torch(W), from_torch(b)});
        at += out * in + out;
    }
    const int64_t o = 2 + 2 * L;
    ZonotopeBatchOptions options;
    options.num_approx_err =
        spec[o + 1] < 0 ? std::numeric_limits<double>::infinity() : double(spec[o + 1]);
    options.poly_method = spec[o + 2] ? "singh" : "bounds";
    options.approx_error_order = spec[o + 3] ? "length" : "sequential";
    return {NeuralNetwork(layers, acts), options, spec[o] != 0, sizes};
}

/// theta of the network: its W and b flattened and concatenated (differentiable in them).
torch::Tensor aux_theta(const NeuralNetwork &nn) {
    std::vector<torch::Tensor> parts;
    for (const NeuralNetwork::Layer &layer : nn.layers()) {
        parts.push_back(to_torch(layer.W).reshape({-1}));
        parts.push_back(to_torch(layer.b).reshape({-1}));
    }
    return torch::cat(parts);
}

/// The gradients in the weights in theta's layout.
torch::Tensor aux_theta_grad(const WeightGradients &w) {
    std::vector<torch::Tensor> parts;
    for (std::size_t k = 0; k < w.W.size(); ++k) {
        parts.push_back(to_torch(w.W[k]).reshape({-1}));
        parts.push_back(to_torch(w.b[k]).reshape({-1}));
    }
    return torch::cat(parts);
}


// The functions -----------------------------------------------------------------------------------

struct ZonotopeFunction : torch::autograd::Function<ZonotopeFunction> {
    static tensor_list forward(AutogradContext *ctx, const torch::Tensor &theta,
                               const torch::Tensor &spec, const torch::Tensor &c,
                               const torch::Tensor &G) {
        const Rebuilt r = aux_rebuild(theta, spec);
        const ZonotopeBatch Y =
            r.net.evaluate_zonotope_batch(from_torch(c), from_torch(G), r.options);
        const torch::Tensor yc = to_torch(Y.c), y_gen = to_torch(Y.G);
        // no radius: an empty one, so that the outputs are always three
        const torch::Tensor dr =
            Y.dr.defined() ? to_torch(Y.dr) : torch::zeros({c.size(0), 0}, c.options());
        ctx->save_for_backward({theta, spec, c, G});
        ctx->saved_data["g_sizes"] = y_gen.sizes().vec();
        ctx->saved_data["dr_defined"] = Y.dr.defined();
        return {yc, y_gen, dr};
    }

    static tensor_list backward(AutogradContext *ctx, tensor_list grads) {
        const auto saved = ctx->get_saved_variables();
        const torch::Tensor &theta = saved[0], &spec = saved[1], &c = saved[2], &G = saved[3];
        const Rebuilt r = aux_rebuild(theta, spec);
        const auto g_sizes = ctx->saved_data["g_sizes"].toIntVector();
        const bool has_dr = ctx->saved_data["dr_defined"].toBool();
        const int64_t B = c.size(0), m = r.sizes.back();
        // an output without a gradient has gradient 0
        const auto fill = [&](const torch::Tensor &g, at::IntArrayRef shape) {
            return g.defined() ? g : torch::zeros(shape, c.options());
        };
        const torch::Tensor gc = fill(grads[0], {B, m}), g_gen = fill(grads[1], g_sizes);
        const torch::Tensor gdr = has_dr ? fill(grads[2], {B, m}) : torch::Tensor();
        WeightGradients w;
        const ZonotopeBatch H = r.net.backprop_zonotope_batch(
            from_torch(c), from_torch(G), from_torch(gc), from_torch(g_gen),
            has_dr ? from_torch(gdr) : Tensor(), r.options, r.exact, w);
        // the gradient of theta, the spec has none, then the sets' gradients
        return {aux_theta_grad(w), torch::Tensor(), to_torch(H.c), to_torch(H.G)};
    }
};

struct IntervalFunction : torch::autograd::Function<IntervalFunction> {
    static tensor_list forward(AutogradContext *ctx, const torch::Tensor &theta,
                               const torch::Tensor &spec, const torch::Tensor &l,
                               const torch::Tensor &u) {
        const Rebuilt r = aux_rebuild(theta, spec);
        const auto [yl, yu] = r.net.evaluate_interval_batch(from_torch(l), from_torch(u));
        // what the backward pass needs again
        ctx->save_for_backward({theta, spec, l, u});
        return {to_torch(yl), to_torch(yu)};
    }

    static tensor_list backward(AutogradContext *ctx, tensor_list grads) {
        const auto saved = ctx->get_saved_variables();
        const torch::Tensor &theta = saved[0], &spec = saved[1], &l = saved[2], &u = saved[3];
        const Rebuilt r = aux_rebuild(theta, spec);
        const int64_t B = l.size(0), m = r.sizes.back();
        const torch::Tensor gl = grads[0].defined() ? grads[0] : torch::zeros({B, m}, l.options());
        const torch::Tensor gu = grads[1].defined() ? grads[1] : torch::zeros({B, m}, l.options());
        WeightGradients w;
        const auto [hl, hu] = r.net.backprop_interval_batch(from_torch(l), from_torch(u),
                                                            from_torch(gl), from_torch(gu), w);
        return {aux_theta_grad(w), torch::Tensor(), to_torch(hl), to_torch(hu)};
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

// The entry points --------------------------------------------------------------------------------

ZonotopeBatch evaluate_zonotope_batch_custom(const NeuralNetwork &nn, const Tensor &c,
                                             const Tensor &G, const ZonotopeBatchOptions &options,
                                             bool exact) {
    // check inputs
    InputChecks checks;

    // 1. refused for anything but a dense chain
    if (!(nn.is_dense() && nn.is_chain())) {
        CORA_FAIL(Error::not_supported,
                  "evaluate_zonotope_batch_custom: the layers must be a dense chain");
    }
    // 2. the sets come out of the function, the radius only if there is one
    const tensor_list out = ZonotopeFunction::apply(aux_theta(nn), aux_spec(nn, options, exact),
                                                    to_torch(c), to_torch(G));
    // 3. the outputs as tensors
    return {from_torch(out[0]), from_torch(out[1]),
            out[2].size(1) == 0 ? Tensor() : from_torch(out[2])};
}

std::pair<Tensor, Tensor> evaluate_interval_batch_custom(const NeuralNetwork &nn, const Tensor &l,
                                                         const Tensor &u) {
    // check inputs
    InputChecks checks;

    // 1. refused for anything but a dense chain
    if (!(nn.is_dense() && nn.is_chain())) {
        CORA_FAIL(Error::not_supported,
                  "evaluate_interval_batch_custom: the layers must be a dense chain");
    }
    // 2. the interval comes out of the interval function
    const tensor_list out =
        IntervalFunction::apply(aux_theta(nn), aux_spec(nn, {}, true), to_torch(l), to_torch(u));
    // 3. the bounds as tensors
    return {from_torch(out[0]), from_torch(out[1])};
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

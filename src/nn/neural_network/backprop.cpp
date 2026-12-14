// backprop - the gradient of a network at its input, at points and over intervals
//
// The reverse pass of the chain rule through the layers: an activation scales the gradient by its
// derivative at its input, an affine layer maps it by W^T. At points the input of each layer is
// the value of the forward pass; over an interval the gradient's bounds [gl, gu] go back with the
// interval arithmetic's intervals as the layers' inputs (Gowal et al. 2019: an affine layer maps
// the midpoint of the gradient by W^T and its radius by |W|^T). The weights are not updated (the
// network is immutable here). propagate_bounds carries the bounds of one activation layer's input
// through the layers to the next activation layer, where they meet the bounds stored there. Raises
// Error::dimension_mismatch if the points, the interval or the gradients are not rows of the
// network's sizes, Error::not_supported if the layers are no chain (residuals or skips; the
// gradients in the weights need dense layers), and Error::wrong_value if propagate_bounds has no
// layer i or not one bound per layer.
//
// Syntax:
//           Tensor g = nn.backprop(x, grad_out);
//           auto [gl, gu] = nn.backprop_interval_batch(l, u, gl_out, gu_out);
//           bounds = nn.propagate_bounds(bounds, i);
//
// Inputs:
//           nn - the network, a chain
//           x - the points (B, in)
//           grad_out - the gradient of the loss at the output of the network at x (B, out)
//           l - the lower ends of the input intervals (B, in)
//           u - the upper ends of the input intervals (B, in)
//           gl_out - the lower bounds of the gradient at the output (B, out)
//           gu_out - the upper bounds of the gradient at the output (B, out)
//           bounds - the bounds of the inputs of the activation layers, one per layer
//           i - the layer whose bounds are propagated
//
// Outputs:
//           g - the gradient of the loss at the input (B, in)
//           gl - the lower bounds of the gradient at the input (B, in)
//           gu - the upper bounds of the gradient at the input (B, in)
//           bounds - the bounds after the propagation, per layer l and u (n) of its neurons
//
// See also: cora/nn/neural_network/neural_network.h, sensitivity.cpp
//
// References:
//    [1] S. Gowal, K. Dvijotham, R. Stanforth, R. Bunel, C. Qin, J. Uesato, R. Arandjelovic,
//        T. Mann, P. Kohli. "On the effectiveness of interval bound propagation for training
//        verifiably robust models", arXiv:1810.12715, 2018.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/backprop.m
// CORA: nn/@neuralNetwork/backpropIntervalBatch.m
// CORA: nn/@neuralNetwork/propagateBounds.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/nn_results.h"
#include "global/format.h"
#include "nn/neural_network/private/priv_layers.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The intervals -----------------------------------------------------------------------------------

/// The intervals of the pre-activations of every layer (rows (B, out)) by interval arithmetic from
/// the interval [l, u] (B, in): the midpoint through the layer, the radius through |W|.
std::vector<std::pair<Tensor, Tensor>> aux_boxes(const NeuralNetwork &nn, const Tensor &l,
                                                 const Tensor &u) {
    std::vector<std::pair<Tensor, Tensor>> pre;
    Tensor lo = l, hi = u;
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        const Layer &layer = nn.pairs().layers[k];
        const Tensor mid = (lo + hi) * 0.5, rad = (hi - lo) * 0.5;
        const Tensor c = layer.rows(mid) + layer.b, r = layer.abs_rows(rad);
        pre.emplace_back(c - r, c + r);
        std::tie(lo, hi) = priv_activation_box(nn.pairs().activations[k], c - r, c + r);
    }
    return pre;
}


// The gradient over an interval -------------------------------------------------------------------

/// Raises if the inputs of aux_backprop_interval_batch are wrong.
void aux_check_inputs(const Tensor &l, const Tensor &u, const NeuralNetwork &nn, const Tensor &gl,
                      const Tensor &gu, WeightGradients *weights) {
    // the interval and the gradients' bounds are rows of the sizes of the network
    if (!(l.shape() == u.shape() && l.ndim() == 2 && l.shape()[1] == nn.input_dim() &&
          gl.shape() == gu.shape() && gl.ndim() == 2 && gl.shape()[0] == l.shape()[0] &&
          gl.shape()[1] == nn.output_dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the interval is rows (B, " + std::to_string(nn.input_dim()) +
                      ") and the gradient bounds (B, " + std::to_string(nn.output_dim()) +
                      "), got " + shape_text(l.shape()) + " and " + shape_text(gl.shape()));
    }
    if (!(nn.is_chain() && (!weights || nn.is_dense()))) {
        CORA_FAIL(Error::not_supported, std::string("the layers must be a chain (dense with "
                                                    "weights), no residuals or skips"));
    }
}

/// The bounds of the gradient at the input over the interval [l, u]; with the weights' gradients
/// when `weights` is given.
std::pair<Tensor, Tensor> aux_backprop_interval_batch(const NeuralNetwork &nn, const Tensor &l,
                                                      const Tensor &u, const Tensor &gl,
                                                      const Tensor &gu, WeightGradients *weights) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(l, u, nn, gl, gu, weights);
    }

    const std::size_t K = nn.pairs().layers.size();
    // the intervals of the pre-activations, and of each layer's input
    const auto pre = aux_boxes(nn, l, u);
    std::vector<std::pair<Tensor, Tensor>> in{{l, u}};
    for (std::size_t k = 0; k + 1 < K && weights; ++k) {
        in.push_back(priv_activation_box(nn.pairs().activations[k], pre[k].first, pre[k].second));
    }
    if (weights) {
        weights->W.assign(K, Tensor());
        weights->b.assign(K, Tensor());
    }
    Tensor lo = gl, hi = gu;
    for (std::size_t k = K; k-- > 0;) {
        // the activation: the derivative at the lower (upper) end scales the lower (upper) bound
        const Activation act = nn.pairs().activations[k];
        lo = priv_slope_times_t(act, priv_derivative(act, pre[k].first), lo);
        hi = priv_slope_times_t(act, priv_derivative(act, pre[k].second), hi);
        // the weights: (gu + gl) mu^T + (gu - gl) r^T .* sign(W), and the bias sum (gu + gl)
        if (weights) {
            const Tensor mu = (in[k].first + in[k].second) * 0.5,
                         r = (in[k].second - in[k].first) * 0.5;
            const Tensor sign_w = nn.pairs().layers[k].W.sign();
            weights->W[k] = (hi + lo).matrix_transpose().matmul(mu) +
                            (hi - lo).matrix_transpose().matmul(r).multiply(sign_w);
            weights->b[k] = (hi + lo).sum(0);
        }
        // the affine map of the layer: W^T the middle of the bounds, |W|^T the radius
        const Tensor mid = nn.pairs().layers[k].rows_t((hi + lo) * 0.5);
        const Tensor rad = nn.pairs().layers[k].abs_rows_t((hi - lo) * 0.5);
        lo = mid - rad;
        hi = mid + rad;
    }
    return {lo, hi};
}


// The bounds of a layer's input -------------------------------------------------------------------

/// Whether the bounds count: they are set and without a NaN.
bool aux_has_bounds(const NnBounds &b) {
    return b.l.defined() && b.u.defined() && !b.l.isnan().any(0).item() &&
           !b.u.isnan().any(0).item();
}

/// The bounds after the activation of layer `first`, through the layers up to the next activation,
/// whose bounds are these or their intersection with the stored ones.
std::vector<NnBounds> aux_propagate(const std::vector<Layer> &layers,
                                    const std::vector<Activation> &activations,
                                    std::vector<NnBounds> bounds, std::size_t first) {
    auto [lo, hi] = priv_activation_box(activations[first], bounds[first].l.expand_dims(0),
                                        bounds[first].u.expand_dims(0));
    for (std::size_t j = first + 1; j < layers.size(); ++j) {
        const Tensor mid = (lo + hi) * 0.5, rad = (hi - lo) * 0.5;
        const Tensor c = layers[j].rows(mid) + layers[j].b, r = layers[j].abs_rows(rad);
        lo = c - r;
        hi = c + r;
        if (activations[j] == Activation::identity) {
            continue;
        }
        // an activation layer: its bounds are these, or the intersection with the stored ones
        if (aux_has_bounds(bounds[j])) {
            lo = lo.maximum(bounds[j].l.expand_dims(0));
            hi = hi.minimum(bounds[j].u.expand_dims(0));
        }
        bounds[j] = {lo.squeeze(0), hi.squeeze(0)};
        return bounds;
    }
    return bounds;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NeuralNetwork::backprop are wrong.
void aux_check_inputs(const NeuralNetwork &self, const Tensor &x, const Tensor &grad_out) {
    if (!(x.ndim() == 2 && x.shape()[1] == self.input_dim() && grad_out.ndim() == 2 &&
          grad_out.shape()[0] == x.shape()[0] && grad_out.shape()[1] == self.output_dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the points are rows (B, " + std::to_string(self.input_dim()) +
                      ") and the gradients (B, " + std::to_string(self.output_dim()) + "), got " +
                      shape_text(x.shape()) + " and " + shape_text(grad_out.shape()));
    }
    if (!(self.is_chain())) {
        CORA_FAIL(Error::not_supported,
                  std::string("the layers must be a chain (no residuals or skips)"));
    }
}

/// Raises if the inputs of NeuralNetwork::propagate_bounds are wrong.
void aux_check_inputs(const NeuralNetwork &self, const std::vector<Layer> &layers, int64_t i,
                      const std::vector<NnBounds> &bounds) {
    const int64_t K = int64_t(layers.size());
    if (!(i >= 0 && i < K && int64_t(bounds.size()) == K)) {
        CORA_FAIL(Error::wrong_value, "the layer " + std::to_string(i) +
                                          " and one bound per layer (" + std::to_string(K) +
                                          "), got " + std::to_string(bounds.size()));
    }
    if (!(self.is_chain())) {
        CORA_FAIL(Error::not_supported,
                  std::string("the layers must be a chain (no residuals or skips)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The gradient at points --------------------------------------------------------------------------

Tensor NeuralNetwork::backprop(const Tensor &x, const Tensor &grad_out) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x, grad_out);
    }

    // 1. the forward pass: the input of each activation
    std::vector<Tensor> pre;
    // 2. the input of the first layer
    Tensor h = x;
    // 3. the layers in turn
    for (std::size_t k = 0; k < pairs_.layers.size(); ++k) {
        pre.push_back(pairs_.layers[k].rows(h) + pairs_.layers[k].b);
        h = pairs_.activations[k] == Activation::group_sort
                ? priv_group_sort(pre.back(), pairs_.layers[k].group_size)
                : priv_apply(pairs_.activations[k], pre.back());
    }
    // 4. the reverse pass: the derivative of the activation, then W^T
    Tensor g = grad_out;
    // 5. the layers in reverse
    for (std::size_t k = pairs_.layers.size(); k-- > 0;) {
        g = pairs_.activations[k] == Activation::group_sort
                ? priv_group_sort_t(pre[k], g, pairs_.layers[k].group_size)
                : priv_slope_times_t(pairs_.activations[k],
                                     priv_derivative(pairs_.activations[k], pre[k]), g);
        g = pairs_.layers[k].rows_t(g);
    }
    // 6. the gradient at the input
    return g;
}


// The gradient over an interval -------------------------------------------------------------------

std::pair<Tensor, Tensor> NeuralNetwork::backprop_interval_batch(const Tensor &l, const Tensor &u,
                                                                 const Tensor &gl,
                                                                 const Tensor &gu) const {
    // 1. the gradients of the interval batch
    return aux_backprop_interval_batch(*this, l, u, gl, gu, nullptr);
}

std::pair<Tensor, Tensor> NeuralNetwork::backprop_interval_batch(const Tensor &l, const Tensor &u,
                                                                 const Tensor &gl, const Tensor &gu,
                                                                 WeightGradients &weights) const {
    // 1. the gradients of the interval batch and the weights
    return aux_backprop_interval_batch(*this, l, u, gl, gu, &weights);
}

// The bounds of a layer's input -------------------------------------------------------------------

std::vector<NnBounds> NeuralNetwork::propagate_bounds(std::vector<NnBounds> bounds,
                                                      int64_t i) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, pairs_.layers, i, bounds);
    }

    // 1. the layer, as an index
    const std::size_t first = std::size_t(i);
    // 2. no activation or no bounds: nothing to propagate
    if (pairs_.activations[first] == Activation::identity || !aux_has_bounds(bounds[first])) {
        return bounds;
    }
    // 3. the bounds after the activation, through the layers up to the next activation
    return aux_propagate(pairs_.layers, pairs_.activations, std::move(bounds), first);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// conv2d - the linear part of a network layer: a matrix, a 2-D convolution or a gather
//
// A layer maps rows h (..., in) to W h + b (..., out). W is a dense matrix, a convolution (ONNX's
// Conv of a (channels, height, width) input in C order, with strides, pads, dilations and groups)
// or a gather (each output an input or 0, times an optional factor: ONNX's Transpose, Pad, Slice,
// the front end's products and softmax; Reshape and Flatten are the identity on rows in C order).
// A convolution is never made a matrix: its rows are the patches of the input times the kernel
// (im2col), and its transpose multiplies by the kernel's transpose and folds the patches back onto
// the input pixels (col2im), so W^T y costs what W x does. The generator axis of a batch of
// zonotopes is just more rows, so a zonotope passes through exactly. A ConvTranspose is the
// transposed product of the convolution it inverts; a reshape is a gather, its gradient scatters
// back. Raises Error::wrong_input_in_constructor if the kernel does not fit the input, a bias or
// scale has not one entry per output, or a gather index is out of range.
//
// Syntax:
//           L = NeuralNetwork::Layer::conv2d(kernel, bias, input, spec);
//           L = NeuralNetwork::Layer::conv_transpose2d(kernel, bias, output, spec);
//           L = NeuralNetwork::Layer::gather(index, inputs, bias);
//           L = NeuralNetwork::Layer::gather(index, inputs, bias, scale);
//           y = L.rows(x) + L.b;
//           g = L.rows_t(y);
//           r = L.abs_rows(dr);
//
// Inputs:
//           kernel - the weights (out, in / groups, kh, kw); of a transposed convolution
//             (in, out / groups, kh, kw)
//           bias - one entry per output (out channels times output pixels), or per output of a
//             gather
//           input - the shape (channels, height, width) of the input in C order
//           output - the shape (channels, height, width) of the output of a transposed convolution
//           spec - strides, dilations, pads and groups
//           index - the input each output reads (outputs); negative: 0
//           inputs - the number of inputs of a gather
//           scale - the factor of each output (outputs); default 1
//           x - rows (..., in)
//           y - rows (..., out)
//           dr - radii, rows (..., in)
//
// Outputs:
//           L - the layer: rows maps (..., in) to (..., out), rows_t maps (..., out) to (..., in)
//             and abs_rows maps by the absolute values of the weights
//           y - the outputs of the layer on rows x (..., out)
//           g - the rows y mapped back by the transpose (..., in)
//           r - the radii dr mapped by the absolute values (..., out)
//
// See also: cora/nn/neural_network/neural_network.h, priv_zono_batch.h
//
// References:
//    [1] K. Chellapilla, S. Puri, P. Simard. "High performance convolutional neural networks for
//        document processing", IWFHR 2006.

// Authors:       Claude Opus 5.5
// Written:       22-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/layers/linear/nnConv2DLayer.m
// CORA: nn/layers/linear/nnConvTranspose2DLayer.m
// CORA: nn/layers/other/nnReshapeLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/neural_network.h"
#include "global/format.h"
#include "global/tensor/derived.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

// The plan ----------------------------------------------------------------------------------------

/// What a convolution or a gather needs per product: the index lists and the kernel as matrices.
struct NeuralNetwork::LinearPlan {
    bool conv = false, transposed = false; ///< transposed: ConvTranspose, the convolution's W^T
    int64_t in = 0, out = 0;
    // a convolution: channels, pixels and kernel offsets; the patch and transposed index lists
    int64_t cin = 0, cout = 0, pixels_in = 0, pixels_out = 0, offsets = 0;
    // (col2im: the fold positions of each input pixel, into P offsets, fold of them)
    std::vector<int64_t> patch, col2im;
    int64_t fold = 1;
    Tensor K, abs_k, KT, abs_kt; ///< (cin offsets, cout) and its transpose (cout, cin offsets)
    // a gather: the input of each output, the fan outputs of each input (out: none)
    std::vector<int64_t> index, inverse;
    int64_t fan = 1;
    Tensor scale, abs_scale; ///< the factor of each output (1, out) and |factor|; undefined: 1
    /// A convolution's kernel (cout, cin / groups, kh, kw), its absolute values, its input and
    /// output sizes and its spec, for the tensors' own convolution (`native`: use it).
    Tensor kernel, abs_kernel;
    std::array<int64_t, 2> size{0, 0}, size_out{0, 0};
    Tensor::ConvSpec spec;
    bool native = false;
    /// The largest sum of |kernel| over the entries of one output (`mass_out`) and of one input
    /// channel (`mass_in`): the scale of the rounding of the native products of radii.
    double mass_out = 0, mass_in = 0;
    /// Windows side by side (conv_windows, gather_windows): the lists index all of them, the
    /// rows' first axis counts them, and `in`, `out` are one window's (0: none).
    int64_t windows = 0;
};

namespace {
// Patches and gathers ----------------------------------------------------------------------------

/// The rows (N, k) of the leading axes of x (..., k), and back.
Tensor aux_flat(const Tensor &x, int64_t k) {
    // the rows are the leading dimensions (numel / k fails for a layer without neurons, k = 0)
    int64_t rows = 1;
    for (int64_t i = 0; i + 1 < x.ndim(); ++i) {
        rows *= x.shape()[i];
    }
    return x.reshape({rows, k});
}
Tensor aux_unflat(const Tensor &y, const Tensor &like, int64_t k) {
    std::vector<int64_t> shape = like.shape();
    shape.back() = k;
    return y.reshape(shape);
}

/// The columns of x (N, c, p) at the indices of a list into p + 1 (p: zero), as (N, c, size).
Tensor aux_gather(const Tensor &x, const std::vector<int64_t> &idx) {
    const Tensor padded = Tensor::concat({x, x.zeros_like({x.shape()[0], x.shape()[1], 1})}, 2);
    return padded.take(idx, 2);
}

/// The convolution's product: rows X (N, cin pixels_in), their patches (N, cin offsets, P) by
/// the patch list (offset-major), times KT (cout, cin offsets) per row: (N, cout P), no transposes.
Tensor aux_conv(const Tensor &X, const NeuralNetwork::LinearPlan &p, const Tensor &KT) {
    const int64_t N = X.shape()[0], P = p.pixels_out;
    const Tensor patches =
        aux_gather(X.reshape({N, p.cin, p.pixels_in}), p.patch).reshape({N, p.cin * p.offsets, P});
    return KT.matmul(patches).reshape({N, p.cout * P});
}

/// The transposed product: K (cin offsets, cout) times the rows Y (N, cout, P) are the patches'
/// values, folded back onto the input pixels (col2im), (N, cin pixels_in).
Tensor aux_conv_t(const Tensor &Y, const NeuralNetwork::LinearPlan &p, const Tensor &K) {
    const int64_t N = Y.shape()[0], P = p.pixels_out, KK = p.offsets;
    const Tensor cols = K.matmul(Y.reshape({N, p.cout, P})).reshape({N, p.cin, KK * P});
    return aux_gather(cols, p.col2im)
        .reshape({N, p.cin, p.pixels_in, p.fold})
        .sum(-1)
        .reshape({N, p.cin * p.pixels_in});
}

/// The convolution or its transpose by the tensors' own operation (Tensor::conv2d). The products
/// of radii (`absolute`) gain the rounding's slack: (4 n + 256) ulps of the largest radius times
/// the kernel's mass, n the terms of a sum (a sum in any order, a library's fast transforms).
Tensor aux_native(const Tensor &X, const NeuralNetwork::LinearPlan &p, bool absolute,
                  bool transposed) {
    const int64_t N = X.shape()[0];
    const Tensor &k = absolute ? p.abs_kernel : p.kernel;
    const Tensor Y = transposed ? X.reshape({N, p.cout, p.size_out[0], p.size_out[1]})
                                      .conv_transpose2d(k, p.size, p.spec)
                                      .reshape({N, p.cin * p.pixels_in})
                                : X.reshape({N, p.cin, p.size[0], p.size[1]})
                                      .conv2d(k, p.spec)
                                      .reshape({N, p.cout * p.pixels_out});
    if (!absolute) {
        return Y;
    }
    // the channels of one group (an exact integer division)
    const int64_t per_group = std::max(p.cin, p.cout) / p.spec.groups;
    const double terms = double(per_group * p.offsets);
    const double slack =
        (4.0 * terms + 256.0) * machine_eps(X.dtype()) * (transposed ? p.mass_in : p.mass_out);
    return Y + X.abs().max(-1, true) * slack;
}

/// The fold lists of a convolution's transpose from the patch entries of each input pixel.
void aux_fold(NeuralNetwork::LinearPlan &p, const std::vector<std::vector<int64_t>> &entries) {
    for (const std::vector<int64_t> &e : entries) {
        p.fold = std::max(p.fold, int64_t(e.size()));
    }
    p.col2im.assign(std::size_t(p.pixels_in * p.fold), p.pixels_out * p.offsets);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        for (std::size_t t = 0; t < entries[i].size(); ++t) {
            p.col2im[i * std::size_t(p.fold) + t] = entries[i][t];
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// The output size (height, width) of a convolution of the input (channels, height, width) by the
/// kernel (out channels, in channels per group, height, width).
std::pair<int64_t, int64_t> aux_output_size(const std::vector<int64_t> &k,
                                            const std::vector<int64_t> &input,
                                            const NeuralNetwork::Conv2d &spec) {
    const int64_t H = input[1], Wd = input[2], kh = k[2], kw = k[3];
    const auto [sh, sw] = spec.stride;
    const auto [dh, dw] = spec.dilation;
    return {(H + spec.pads[0] + spec.pads[2] - dh * (kh - 1) - 1) / sh + 1,
            (Wd + spec.pads[1] + spec.pads[3] - dw * (kw - 1) - 1) / sw + 1};
}

/// Raises if the inputs of Layer::conv2d are wrong.
void aux_check_inputs(const std::vector<int64_t> &k, const Tensor &bias, bool check_bias,
                      const std::vector<int64_t> &input, const NeuralNetwork::Conv2d &spec) {
    if (!(k.size() == 4 && input.size() == 3 && spec.groups >= 1 &&
          input[0] == k[1] * spec.groups && k[0] % spec.groups == 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer::conv2d: the kernel (out, in / groups, kh, kw) " + shape_text(k) +
                      " does not fit the input (channels, height, width) " + shape_text(input) +
                      " with " + std::to_string(spec.groups) + " groups");
    }
    const auto [Ho, Wo] = aux_output_size(k, input, spec);
    if (!(Ho >= 1 && Wo >= 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Layer::conv2d: the output has no pixel"));
    }
    const int64_t out = k[0] * Ho * Wo;
    if (!(!check_bias || bias.shape() == std::vector<int64_t>({out}))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer::conv2d: the bias must be a vector (" + std::to_string(out) +
                      "), one entry per output, got " + shape_text(bias.shape()));
    }
}

/// Raises if the inputs of Layer::conv_transpose2d are wrong: the bias has one entry per input
/// pixel of the convolution (the size of its output).
void aux_check_inputs(const Tensor &bias, const std::vector<int64_t> &output) {
    int64_t size = 1;
    for (const int64_t d : output) {
        size *= d;
    }
    if (!(bias.shape() == std::vector<int64_t>({size}))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Layer::conv_transpose2d: the bias must be a vector (" + std::to_string(size) +
                      "), one entry per output");
    }
}

/// Raises if the inputs of Layer::conv_reads are wrong.
void aux_check_inputs(const NeuralNetwork::Layer &self) {
    if (!(self.conv_pixels(true) > 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("Layer::conv_reads: the layer is no convolution"));
    }
}

/// Raises if the inputs of Layer::conv_windows are wrong.
void aux_check_inputs(const NeuralNetwork::Layer &conv, int64_t m_out, int64_t m_in,
                      const std::vector<int64_t> &out_pixels,
                      const std::vector<int64_t> &in_pixels) {
    // a convolution, and as many windows of output pixels as of input pixels
    if (!(conv.conv_pixels(true) > 0 && m_out > 0 && m_in > 0 &&
          int64_t(out_pixels.size()) % m_out == 0 &&
          int64_t(in_pixels.size()) / m_in == int64_t(out_pixels.size()) / m_out &&
          int64_t(in_pixels.size()) % m_in == 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Layer::conv_windows: a convolution and as many windows of "
                              "output pixels as of input pixels are needed"));
    }
}

/// Raises if the inputs of Layer::aux_windows are wrong.
void aux_check_inputs(const std::vector<int64_t> &shape, const NeuralNetwork::LinearPlan &p,
                      bool transposed) {
    const int64_t B = p.windows, from = transposed ? p.out : p.in;
    if (!((shape.size() == 2 || shape.size() == 3) && shape[0] == B && shape.back() == from)) {
        CORA_FAIL(Error::dimension_mismatch, "Layer: the rows of " + std::to_string(B) +
                                                 " windows need the shape (" + std::to_string(B) +
                                                 ", ..., " + std::to_string(from) + "), got " +
                                                 shape_text(shape));
    }
}

/// Raises if an index is out of range, or the bias or the scale has not one entry per output.
void aux_check_gather(const std::vector<int64_t> &index, int64_t inputs, const Tensor &bias,
                      const Tensor &scale) {
    for (const int64_t j : index) {
        if (!(j < inputs)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "Layer::gather: the index " + std::to_string(j) + " is out of range");
        }
    }
    const std::vector<int64_t> out({int64_t(index.size())});
    if (!(bias.shape() == out)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Layer::gather: the bias needs one entry per output"));
    }
    if (scale.defined() && !(scale.shape() == out)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Layer::gather: the scale needs one entry per output"));
    }
}

/// Raises if the index has no m entries a window, or an entry is out of range.
void aux_check_windows(const std::vector<int64_t> &index, int64_t m, int64_t inputs) {
    if (!(m > 0 && inputs > 0 && int64_t(index.size()) % m == 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Layer::gather_windows: the index needs m entries a window"));
    }
    for (const int64_t e : index) {
        if (!(e < inputs)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("Layer::gather_windows: an index is out of range"));
        }
    }
}


// The steps of the plans -------------------------------------------------------------------------

/// The sizes and counts of the plan of a convolution of the input (channels, height, width) by the
/// kernel (out channels, in channels per group, height, width).
void aux_conv_counts(NeuralNetwork::LinearPlan &plan, const std::vector<int64_t> &k,
                     const std::vector<int64_t> &input, const NeuralNetwork::Conv2d &spec) {
    const int64_t cin = input[0], H = input[1], Wd = input[2], cout = k[0], kh = k[2], kw = k[3];
    const auto [Ho, Wo] = aux_output_size(k, input, spec);
    plan.conv = true;
    plan.cin = cin;
    plan.cout = cout;
    plan.pixels_in = H * Wd;
    plan.pixels_out = Ho * Wo;
    plan.offsets = kh * kw;
    plan.in = cin * H * Wd;
    plan.out = cout * Ho * Wo;
    plan.size = {H, Wd};
    plan.size_out = {Ho, Wo};
}

/// The patch and fold lists of the tensors' convolution (derived.cpp), its kernel and spec, and the
/// largest mass of the kernel per output and per input channel.
void aux_conv_lists(NeuralNetwork::LinearPlan &plan, const Tensor &kernel,
                    const NeuralNetwork::Conv2d &spec) {
    const std::vector<int64_t> k = kernel.shape();
    plan.spec = {spec.stride, spec.dilation, spec.pads, spec.groups};
    derived::ConvLists lists =
        derived::conv_lists(plan.size[0], plan.size[1], k[2], k[3], plan.spec);
    plan.patch = std::move(lists.patch);
    plan.col2im = std::move(lists.col2im);
    plan.fold = lists.fold;
    plan.kernel = kernel;
    plan.abs_kernel = kernel.abs();
    const int64_t per = (plan.cin / spec.groups) * k[2] * k[3];
    plan.mass_out = plan.abs_kernel.reshape({plan.cout, per}).sum(1).max().item();
    plan.mass_in =
        plan.abs_kernel.sum(0).reshape({plan.cin / spec.groups, k[2] * k[3]}).sum(1).max().item();
}

/// The kernel as (cin offsets, cout), zero between groups, and transposed as (cout offsets, cin),
/// on the kernel's backend, and their absolute values.
void aux_kernel_matrices(NeuralNetwork::LinearPlan &plan, const Tensor &kernel, int64_t groups) {
    const std::vector<double> kv = kernel.data();
    const int64_t cin = plan.cin, cout = plan.cout, KK = plan.offsets;
    const int64_t cg = cin / groups, og = cout / groups;
    std::vector<double> M(std::size_t(cin * KK * cout), 0.0);
    for (int64_t o = 0; o < cout; ++o) {
        for (int64_t j = 0; j < cg; ++j) {
            for (int64_t kk = 0; kk < KK; ++kk) {
                const int64_t ci = (o / og) * cg + j;
                const double v = kv[std::size_t((o * cg + j) * KK + kk)];
                M[std::size_t((ci * KK + kk) * cout + o)] = v;
            }
        }
    }
    plan.K = Tensor::like(kernel, M, {cin * KK, cout});
    plan.KT = plan.K.matrix_transpose();
    plan.abs_k = plan.K.abs();
    plan.abs_kt = plan.KT.abs();
}

/// The counts of the plan of all windows of a convolution side by side: one window's sizes.
void aux_window_counts(NeuralNetwork::LinearPlan &plan, const NeuralNetwork::LinearPlan &c,
                       int64_t B, int64_t m_out, int64_t m_in) {
    plan.conv = true;
    plan.windows = B;
    plan.cin = c.cin;
    plan.cout = c.cout;
    plan.offsets = c.offsets;
    plan.pixels_in = B * m_in;
    plan.pixels_out = B * m_out;
    plan.in = c.cin * m_in;
    plan.out = c.cout * m_out;
}

/// Each window's patch entries: the slot of the input pixel in its window (none: zero); the
/// transpose folds the patches back onto each window's input pixels.
void aux_window_patches(NeuralNetwork::LinearPlan &plan, const NeuralNetwork::LinearPlan &c,
                        const std::vector<int64_t> &out_pixels, int64_t m_out,
                        const std::vector<int64_t> &in_pixels, int64_t m_in) {
    const int64_t B = plan.windows, KK = c.offsets;
    const int64_t P = plan.pixels_out, HW = plan.pixels_in;
    plan.patch.assign(std::size_t(P * KK), HW);
    std::vector<std::vector<int64_t>> entries(static_cast<std::size_t>(HW));
    for (int64_t w = 0; w < B; ++w) {
        const auto first = in_pixels.begin() + std::ptrdiff_t(w * m_in);
        for (int64_t s = 0; s < m_out; ++s) {
            const int64_t o = out_pixels[std::size_t(w * m_out + s)];
            for (int64_t kk = 0; o >= 0 && kk < KK; ++kk) {
                const int64_t i = c.patch[std::size_t(kk * c.pixels_out + o)];
                if (i >= c.pixels_in) {
                    continue;
                }
                // the window's input pixels are sorted (after them: -1)
                const auto end = std::find(first, first + std::ptrdiff_t(m_in), int64_t(-1));
                const auto at = std::lower_bound(first, end, i);
                if (at == end || *at != i) {
                    continue;
                }
                const int64_t slot = w * m_in + int64_t(at - first), e = kk * P + w * m_out + s;
                plan.patch[std::size_t(e)] = slot;
                entries[std::size_t(slot)].push_back(e);
            }
        }
    }
    aux_fold(plan, entries);
}

/// The kernel matrices of a convolution, shared by the plan of its windows.
void aux_window_kernels(NeuralNetwork::LinearPlan &plan, const NeuralNetwork::LinearPlan &c) {
    plan.K = c.K;
    plan.KT = c.KT;
    plan.abs_k = c.abs_k;
    plan.abs_kt = c.abs_kt;
}

/// The plan of a gather: the input of each output (an index of none is a zero), and the outputs
/// of each input as a padded list for the transpose, with the factors as a row.
std::shared_ptr<NeuralNetwork::LinearPlan> aux_gather_plan(const std::vector<int64_t> &index,
                                                           int64_t inputs, const Tensor &scale) {
    auto plan = std::make_shared<NeuralNetwork::LinearPlan>();
    plan->in = inputs;
    plan->out = int64_t(index.size());
    // the outputs of each input
    std::vector<std::vector<int64_t>> outputs(static_cast<std::size_t>(inputs));
    for (std::size_t i = 0; i < index.size(); ++i) {
        const int64_t j = index[i];
        plan->index.push_back(j < 0 ? inputs : j);
        if (j >= 0) {
            outputs[std::size_t(j)].push_back(int64_t(i));
        }
    }
    // the transpose sums the fan outputs of each input (padded with none)
    for (const std::vector<int64_t> &o : outputs) {
        plan->fan = std::max(plan->fan, int64_t(o.size()));
    }
    plan->inverse.assign(std::size_t(inputs * plan->fan), plan->out);
    for (std::size_t j = 0; j < outputs.size(); ++j) {
        for (std::size_t t = 0; t < outputs[j].size(); ++t) {
            plan->inverse[j * std::size_t(plan->fan) + t] = outputs[j][t];
        }
    }
    // the factors as a row, broadcast over the rows of a product
    if (scale.defined()) {
        plan->scale = scale.reshape({1, plan->out});
        plan->abs_scale = plan->scale.abs();
    }
    return plan;
}

/// The index of the windows side by side: the inputs of window w stand at w * inputs.
std::vector<int64_t> aux_window_index(const std::vector<int64_t> &index, int64_t m,
                                      int64_t inputs) {
    std::vector<int64_t> all(index.size(), -1);
    for (std::size_t e = 0; e < index.size(); ++e) {
        if (index[e] >= 0) {
            all[e] = (int64_t(e) / m) * inputs + index[e];
        }
    }
    return all;
}

/// The tensor on the dtype and the device (the device of an empty name stays).
Tensor aux_move(const Tensor &t, DType dtype, const std::string &device) {
    if (!t.defined()) {
        return t;
    }
    return (device.empty() ? t : t.to(device)).to(dtype);
}

/// The plan with its kernel matrices and factors moved; the index lists stay on the host.
std::shared_ptr<NeuralNetwork::LinearPlan> aux_moved_plan(const NeuralNetwork::LinearPlan &plan,
                                                          DType dtype, const std::string &device) {
    auto p = std::make_shared<NeuralNetwork::LinearPlan>(plan);
    p->K = aux_move(p->K, dtype, device);
    p->abs_k = aux_move(p->abs_k, dtype, device);
    p->KT = aux_move(p->KT, dtype, device);
    p->abs_kt = aux_move(p->abs_kt, dtype, device);
    p->kernel = aux_move(p->kernel, dtype, device);
    p->abs_kernel = aux_move(p->abs_kernel, dtype, device);
    p->scale = aux_move(p->scale, dtype, device);
    p->abs_scale = aux_move(p->abs_scale, dtype, device);
    return p;
}

/// The product of rows (B, R, from) (or (B, from)) of B windows: each row's windows side by side
/// (R, B from), through the convolution or the gather of all windows, and back.
Tensor aux_windows_product(const NeuralNetwork::LinearPlan &p, const Tensor &x, bool absolute,
                           bool transposed) {
    const int64_t B = p.windows, from = transposed ? p.out : p.in, to = transposed ? p.in : p.out;
    const std::vector<int64_t> shape = x.shape();
    const int64_t R = shape.size() == 3 ? shape[1] : 1;
    Tensor Y;
    if (p.conv) {
        // channel-major: (B, R, c, m) -> (R, c, B m), the convolution, and back
        const int64_t cf = transposed ? p.cout : p.cin, ct = transposed ? p.cin : p.cout;
        const Tensor X = x.reshape({B, R, cf, from / cf})
                             .permute_dims({1, 2, 0, 3})
                             .reshape({R, cf * B * (from / cf)});
        Y = transposed ? aux_conv_t(X, p, absolute ? p.abs_k : p.K)
                       : aux_conv(X, p, absolute ? p.abs_kt : p.KT);
        Y = Y.reshape({R, ct, B, to / ct}).permute_dims({2, 0, 1, 3});
    } else {
        // a gather: (B, R, from) -> (R, B from), the gather of all windows, and back
        const Tensor X = x.reshape({B, R, from}).permute_dims({1, 0, 2}).reshape({R, 1, B * from});
        Y = transposed ? aux_gather(X, p.inverse).reshape({R, B * to, p.fan}).sum(-1)
                       : aux_gather(X, p.index);
        Y = Y.reshape({R, B, to}).permute_dims({1, 0, 2});
    }
    std::vector<int64_t> out = shape;
    out.back() = to;
    return Y.reshape(out);
}

/// The product of a gather (the rows' entries by the index) or its transpose (sums over each
/// input's outputs), times the factors.
Tensor aux_gather_product(const NeuralNetwork::LinearPlan &plan, const Tensor &X, bool absolute,
                          bool transposed, int64_t from, int64_t to) {
    const int64_t N = X.shape()[0];
    const Tensor &f = absolute ? plan.abs_scale : plan.scale;
    if (transposed) {
        const Tensor X3 = (f.defined() ? X.multiply(f) : X).reshape({N, 1, from});
        return aux_gather(X3, plan.inverse).reshape({N, to, plan.fan}).sum(-1);
    }
    Tensor Y = aux_gather(X.reshape({N, 1, from}), plan.index).reshape({N, to});
    if (f.defined()) {
        Y = Y.multiply(f);
    }
    return Y;
}

/// The product of the rows x with the layer's map (or its transpose, or their absolute values): a
/// matrix, a convolution or a gather.
Tensor aux_layer_product(const NeuralNetwork::Layer &layer, const Tensor &x, bool absolute,
                         bool transposed_) {
    const NeuralNetwork::LinearPlan *plan = layer.plan.get();
    // a ConvTranspose is the transposed product of its convolution
    const bool transposed = plan && plan->transposed ? !transposed_ : transposed_;
    const int64_t from = transposed_ ? layer.outputs() : layer.inputs(),
                  to = transposed_ ? layer.inputs() : layer.outputs();
    if (plan && plan->windows > 0) {
        return aux_windows_product(*plan, x, absolute, transposed);
    }
    // the rows as a matrix (N, from)
    const Tensor X = aux_flat(x, from);
    Tensor Y;
    if (!plan) {
        // a matrix: rows times W^T, or times W
        const Tensor M = absolute ? layer.W.abs() : layer.W;
        Y = transposed ? X.matmul(M) : X.matmul(M.matrix_transpose());
    } else if (plan->conv && plan->native) {
        // a convolution by the tensors' own operation
        Y = aux_native(X, *plan, absolute, transposed);
    } else if (plan->conv) {
        // a convolution: the patches times the kernel, or the transposed patches
        Y = transposed ? aux_conv_t(X, *plan, absolute ? plan->abs_k : plan->K)
                       : aux_conv(X, *plan, absolute ? plan->abs_kt : plan->KT);
    } else {
        Y = aux_gather_product(*plan, X, absolute, transposed, from, to);
    }
    return aux_unflat(Y, x, to);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The layers --------------------------------------------------------------------------------------

NeuralNetwork::Layer NeuralNetwork::Layer::conv2d(const Tensor &kernel, const Tensor &bias,
                                                  const std::vector<int64_t> &input,
                                                  const Conv2d &spec, bool check_bias) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(kernel.shape(), bias, check_bias, input, spec);
    }

    // 1. the plan of the convolution
    auto plan = std::make_shared<LinearPlan>();
    // 2. its sizes and counts
    aux_conv_counts(*plan, kernel.shape(), input, spec);
    // 3. the patch and fold lists of the convolution, its kernel and masses
    aux_conv_lists(*plan, kernel, spec);
    // 4. the kernel as matrices, zero between groups, and their absolute values
    aux_kernel_matrices(*plan, kernel, spec.groups);
    // 5. the layer of the plan
    Layer layer{Tensor(), bias};
    // 6. the plan in place of the matrix
    layer.plan = plan;
    // 7. the convolution
    return layer;
}

NeuralNetwork::Layer NeuralNetwork::Layer::gather(const std::vector<int64_t> &index, int64_t inputs,
                                                  const Tensor &bias, const Tensor &scale) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_gather(index, inputs, bias, scale);
    }

    // 1. the plan: the index lists of the gather and of its transpose, the factors
    const auto plan = aux_gather_plan(index, inputs, scale);
    // 2. the layer of the plan
    Layer layer{Tensor(), bias};
    // 3. the plan in place of the matrix
    layer.plan = plan;
    // 4. the gather
    return layer;
}

NeuralNetwork::Layer NeuralNetwork::Layer::conv_transpose2d(const Tensor &kernel,
                                                            const Tensor &bias,
                                                            const std::vector<int64_t> &output,
                                                            const Conv2d &spec) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(bias, output);
    }

    // 1. the convolution from the output (out channels, H, W) back to the input is its transpose
    const Layer conv = conv2d(kernel, kernel.zeros_like({1}), output, spec, false);
    // 2. the plan of the convolution
    auto plan = std::make_shared<LinearPlan>(*conv.plan);
    // 3. its transpose
    plan->transposed = true;
    // 4. with the sizes swapped
    std::swap(plan->in, plan->out);
    // 5. the layer of the plan
    Layer layer{Tensor(), bias};
    // 6. the plan in place of the matrix
    layer.plan = plan;
    // 7. the transposed convolution
    return layer;
}


// The windows -------------------------------------------------------------------------------------

int64_t NeuralNetwork::Layer::conv_channels(bool out) const {
    // check inputs
    InputChecks checks;

    // 1. whether this is a convolution of whole layers
    const bool is = plan && plan->conv && !plan->transposed && plan->windows == 0;
    // 2. its channels, or 0
    return !is ? 0 : out ? plan->cout : plan->cin;
}

int64_t NeuralNetwork::Layer::conv_pixels(bool out) const {
    // check inputs
    InputChecks checks;

    // 1. whether this is a convolution of whole layers
    const bool is = plan && plan->conv && !plan->transposed && plan->windows == 0;
    // 2. its pixels, or 0
    return !is ? 0 : out ? plan->pixels_out : plan->pixels_in;
}

std::vector<int64_t>
NeuralNetwork::Layer::conv_reads(const std::vector<int64_t> &out_pixels) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the patch entries of the pixels, without the padding's
    std::vector<int64_t> reads;
    // 2. the pixels of an output channel
    const int64_t P = plan->pixels_out;
    // 3. the input pixel of each patch entry
    for (const int64_t o : out_pixels) {
        for (int64_t kk = 0; o >= 0 && kk < plan->offsets; ++kk) {
            if (const int64_t i = plan->patch[std::size_t(kk * P + o)]; i < plan->pixels_in) {
                reads.push_back(i);
            }
        }
    }
    // 4. sorted, each once
    std::sort(reads.begin(), reads.end());
    // 5. each once
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
    // 6. the input pixels read
    return reads;
}

NeuralNetwork::Layer NeuralNetwork::Layer::conv_windows(const Layer &conv,
                                                        const std::vector<int64_t> &out_pixels,
                                                        int64_t m_out,
                                                        const std::vector<int64_t> &in_pixels,
                                                        int64_t m_in) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(conv, m_out, m_in, out_pixels, in_pixels);
    }

    // 1. the convolution's plan, whose lists the windows take over
    const NeuralNetwork::LinearPlan &c = *conv.plan;
    // 2. the plan of all windows side by side
    auto plan = std::make_shared<LinearPlan>();
    // 3. one window's sizes
    aux_window_counts(*plan, c, int64_t(out_pixels.size()) / m_out, m_out, m_in);
    // 4. the lists of all windows
    aux_window_patches(*plan, c, out_pixels, m_out, in_pixels, m_in);
    // 5. the convolution's own kernel matrices
    aux_window_kernels(*plan, c);
    // 6. the layer of the plan
    Layer layer{Tensor(), c.K.zeros_like({plan->out})};
    // 7. the plan in place of the matrix
    layer.plan = plan;
    // 8. the windows
    return layer;
}

NeuralNetwork::Layer NeuralNetwork::Layer::gather_windows(const std::vector<int64_t> &index,
                                                          int64_t m, int64_t inputs,
                                                          const Tensor &like) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_windows(index, m, inputs);
    }

    // 1. the number of windows
    const int64_t B = int64_t(index.size()) / m;
    // 2. the windows side by side: one gather of all their inputs
    const Layer whole =
        gather(aux_window_index(index, m, inputs), B * inputs, like.zeros_like({B * m}));
    // 3. the gather's plan
    auto plan = std::make_shared<LinearPlan>(*whole.plan);
    // 4. the windows
    plan->windows = B;
    // 5. one window's inputs
    plan->in = inputs;
    // 6. and outputs
    plan->out = m;
    // 7. the layer of the plan
    Layer layer{Tensor(), like.zeros_like({m})};
    // 8. the plan in place of the matrix
    layer.plan = plan;
    // 9. the windows
    return layer;
}


// The products ------------------------------------------------------------------------------------

int64_t NeuralNetwork::Layer::inputs() const { return plan ? plan->in : W.shape()[1]; }
int64_t NeuralNetwork::Layer::outputs() const { return plan ? plan->out : W.shape()[0]; }

int64_t NeuralNetwork::Layer::work() const {
    // check inputs
    InputChecks checks;

    // 1. the patches of either direction, or the fan of a gather's transpose
    if (!plan) {
        return std::max(inputs(), outputs());
    }
    // 2. a gather: the outputs, or the fan of the inputs
    if (!plan->conv) {
        return std::max(plan->out, plan->in * plan->fan);
    }
    // 3. the tensors' own convolution: no patches, a library's workspace about 4 layers (measured)
    if (plan->native) {
        return 4 * std::max(plan->in, plan->out);
    }
    // 4. the patches of the convolution
    return std::max(plan->pixels_out * plan->offsets, plan->pixels_in * plan->fold) * plan->cin;
}

NeuralNetwork::Layer NeuralNetwork::Layer::native_convolution(bool on) const {
    // check inputs
    InputChecks checks;

    // 1. a convolution (or its transpose) of whole layers: the same plan with the switch
    Layer layer = *this;
    // 2. the switch of the plan
    if (plan && plan->conv && plan->windows == 0 && plan->kernel.defined()) {
        auto p = std::make_shared<LinearPlan>(*plan);
        p->native = on;
        layer.plan = p;
    }
    // 3. a residual's own map as well
    for (Residual &r : layer.residuals) {
        if (r.map) {
            r.map = std::make_shared<Layer>(r.map->native_convolution(on));
        }
    }
    // 4. the layer with the switch
    return layer;
}

Tensor NeuralNetwork::Layer::aux_product(const Tensor &x, bool absolute, bool transposed_) const {
    // check inputs
    InputChecks checks;

    // 1. the rows through the matrix, the convolution or the gather
    return aux_layer_product(*this, x, absolute, transposed_);
}


// The products of the windows ---------------------------------------------------------------------

Tensor NeuralNetwork::Layer::aux_windows(const Tensor &x, bool absolute, bool transposed) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x.shape(), *plan, transposed);
    }

    // 1. the rows of each window through the convolution or the gather of all windows
    return aux_windows_product(*plan, x, absolute, transposed);
}

NeuralNetwork::Layer NeuralNetwork::Layer::to(DType dtype, const std::string &device) const {
    // check inputs
    InputChecks checks;

    // 1. the weights on the dtype and the device
    Layer layer{aux_move(W, dtype, device), aux_move(b, dtype, device)};
    // 2. the kernel matrices move with the layer; the index lists stay on the host
    if (plan) {
        layer.plan = aux_moved_plan(*plan, dtype, device);
    }
    // 3. the graph: the same sources
    layer.source = source;
    // 4. the residuals' maps moved as well
    for (const Residual &r : residuals) {
        layer.residuals.push_back(
            {r.source, r.map ? std::make_shared<Layer>(r.map->to(dtype, device)) : nullptr});
    }
    // 5. the moved layer
    return layer;
}

CORA_FROM_NUMBERS Tensor NeuralNetwork::Layer::dense() const {
    // check inputs
    InputChecks checks;

    // 1. a matrix is dense
    if (!plan) {
        return W;
    }
    // 2. the image of the unit vectors, column by column (a residual's map has no bias)
    const Tensor eye = b.defined() ? b.eye_like(inputs()) : Tensor::eye(inputs());
    // 3. the matrix of the map
    return rows(eye).matrix_transpose();
}

bool NeuralNetwork::Layer::nonnegative() const {
    // check inputs
    InputChecks checks;

    // 1. the weights themselves: a convolution's kernel, a gather's factors (undefined: all 1)
    const auto least = [](const Tensor &t) {
        return t.numel() == 0 ? 0.0 : t.reshape({t.numel()}).min(0).item();
    };
    // 2. a matrix: its entries
    if (!plan) {
        return least(W) >= 0;
    }
    // 3. a convolution: its kernel
    if (plan->conv) {
        return least(plan->K) >= 0;
    }
    // 4. a gather: its factors
    return !plan->scale.defined() || least(plan->scale) >= 0;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_lean_nn_batch - evaluate_zonotope_batch against the CORALean oracle
//
// The oracle's neuralNetwork.evaluate at poly_method "singh" on a zonotope, with the layer kinds
// linear, conv, convTranspose, relu, sign and square: the batch of one zonotope through the network
// (an error generator per neuron of every activation layer, in the order of the neurons) has the
// oracle's center and generators, without the zero generators that the oracle's linear layers add.
// A reshape is the linear kind of its permutation matrix. The maps themselves: W x, |W| x, W^T y
// and |W|^T y of a matrix, a convolution (strides, pads, groups), its transpose and a gather
// (factors of both signs, inputs read twice or never, outputs that read none) are the oracle's
// layer of that kind at the same kernel, of a gather and of all windows its linear layer of the
// matrix that the test writes, also after Layer::to; nonnegative() is the sign of that matrix's
// least entry. The tensors' own convolution has the same products up to the rounding, its radii
// larger by the slack that it documents.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       23-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/evaluateZonotopeBatch.m
// ORACLE: nn/layers/linear/nnConv2DLayer.m
// ORACLE: nn/layers/nonlinear/nnSquareLayer.m
// ORACLE: nn/layers/linear/nnConvTranspose2DLayer.m
// ORACLE: nn/layers/other/nnReshapeLayer.m
// ORACLE: nn/layers/nnLayer.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/conv_transpose2d.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/sign.h"
#include "cora/nn/layer/nonlinear/square.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn/layer/private/priv_windows.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The oracle's set without the zero generators that its linear and conv layers add: the m
/// input generators stay, then each activation layer's (`sizes`: the outputs of the oracle's
/// layers, of an activation the size before).
lean::Zonotope aux_without_bias(const lean::Zonotope &Y, int64_t m,
                                const std::vector<lean::NnLayer> &layers,
                                const std::vector<int64_t> &sizes) {
    const Tensor G = Y.generators().gather();
    // the input's columns, then the activations' (every layer adds one per output)
    std::vector<int64_t> keep;
    keep.reserve(static_cast<std::size_t>(m));
    for (int64_t j = 0; j < m; ++j) {
        keep.push_back(j);
    }
    int64_t h = m;
    for (std::size_t k = 0; k < layers.size(); ++k) {
        const bool affine = layers[k].kind == "linear" || layers[k].kind == "conv" ||
                            layers[k].kind == "convTranspose";
        if (!affine) {
            for (int64_t i = 0; i < sizes[k]; ++i) {
                keep.push_back(h + i);
            }
        }
        h += sizes[k];
    }
    return lean::Zonotope(Y.center().gather(), G.take(keep, -1));
}

/// The batch of one zonotope through the network, as a zonotope.
Zonotope aux_batch(const NeuralNetwork &nn, const Zonotope &Z) {
    ZonotopeBatchOptions options;
    options.poly_method = "singh";
    const ZonotopeBatch Y = nn.evaluate_zonotope_batch(Z.center().expand_dims(0),
                                                       Z.generators().expand_dims(0), options);
    return Zonotope(Y.c.squeeze(0), Y.G.squeeze(0));
}


// The matrices of the maps, written from the kernel or the index ----------------------------------

/// The matrix (out, in) of ONNX's Conv of the input (C, H, W) by the kernel (out channels,
/// C / groups, kh, kw).
Tensor aux_conv_matrix(const Tensor &kernel, const std::vector<int64_t> &input,
                       const Conv2dOptions &spec) {
    const std::vector<double> k = kernel.data();
    const std::vector<int64_t> &s = kernel.shape();
    const int64_t H = input[1], W = input[2], per_group = s[0] / spec.groups;
    // the last place of the kernel in the padded input, then the strides up to it
    const int64_t down = H + spec.pads[0] + spec.pads[2] - spec.dilation[0] * (s[2] - 1) - 1,
                  across = W + spec.pads[1] + spec.pads[3] - spec.dilation[1] * (s[3] - 1) - 1;
    const int64_t Ho = down / spec.stride[0] + 1, Wo = across / spec.stride[1] + 1;
    const int64_t rows = s[0] * Ho * Wo, cols = input[0] * H * W;
    std::vector<double> M(std::size_t(rows * cols), 0.0);
    // the output (o, y, x) reads the input (i, s y + dy, s x + dx) at each entry of its kernel
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t o = row / (Ho * Wo), y = row / Wo % Ho, x = row % Wo;
        for (int64_t e = 0; e < s[1] * s[2] * s[3]; ++e) {
            const int64_t i = (o / per_group) * s[1] + e / (s[2] * s[3]);
            const int64_t v = y * spec.stride[0] - spec.pads[0] +
                              spec.dilation[0] * (e / s[3] % s[2]),
                          h = x * spec.stride[1] - spec.pads[1] + spec.dilation[1] * (e % s[3]);
            // the padding is zero
            if (v >= 0 && v < H && h >= 0 && h < W) {
                M[std::size_t(row * cols + (i * H + v) * W + h)] =
                    k[std::size_t(o * s[1] * s[2] * s[3] + e)];
            }
        }
    }
    return Tensor::from_data(M, {rows, cols});
}

/// The matrix of a gather: output e reads the input index[e] times its factor (-1: none).
Tensor aux_gather_matrix(const std::vector<int64_t> &index, int64_t inputs,
                         const std::vector<double> &scale) {
    std::vector<double> M(index.size() * std::size_t(inputs), 0.0);
    for (std::size_t e = 0; e < index.size(); ++e) {
        if (index[e] >= 0) {
            M[e * std::size_t(inputs) + std::size_t(index[e])] = scale[e];
        }
    }
    return Tensor::from_data(M, {int64_t(index.size()), inputs});
}

/// The window of the matrix M of `channels_out` times `channels_in` blocks: in each block the rows
/// out and the columns in (-1: zero).
Tensor aux_window(const Tensor &M, const std::vector<int64_t> &out, const std::vector<int64_t> &in,
                  int64_t channels_out, int64_t channels_in) {
    const std::vector<double> m = M.data();
    const int64_t rows = M.shape()[0], cols = M.shape()[1];
    std::vector<double> window;
    for (int64_t co = 0; co < channels_out; ++co) {
        for (const int64_t i : out) {
            for (int64_t ci = 0; ci < channels_in; ++ci) {
                for (const int64_t j : in) {
                    const int64_t row = co * (rows / channels_out) + i,
                                  col = ci * (cols / channels_in) + j;
                    window.push_back(i < 0 || j < 0 ? 0.0 : m[std::size_t(row * cols + col)]);
                }
            }
        }
    }
    return Tensor::from_data(
        window, {channels_out * int64_t(out.size()), channels_in * int64_t(in.size())});
}


// The products ------------------------------------------------------------------------------------

/// The oracle's layer of the map on the generators X (columns).
Tensor aux_times(const lean::NnLayer &layer, const Tensor &X) {
    const lean::Zonotope Z(Zonotope(Tensor::zeros({X.shape()[0]}), X.matrix_transpose()));
    // the layer adds the zero generators of its bias
    return lean::evaluate_layer(layer, Z).generators().gather().slice(-1, 0, X.shape()[1]);
}

/// M X by the oracle's linear layer of the matrix M.
Tensor aux_times(const Tensor &M, const Tensor &X) {
    return aux_times(lean::NnLayer::linear(M, Tensor::zeros({M.shape()[0]})), X);
}

/// The oracle's layers of a map: W, |W|, W^T and |W|^T.
struct Reference {
    lean::NnLayer map, radii, transposed, transposed_radii;

    /// The linear layers of the matrix.
    static Reference matrix(const Tensor &W) {
        const auto linear = [](const Tensor &M) {
            return lean::NnLayer::linear(M, Tensor::zeros({M.shape()[0]}));
        };
        const Tensor Wt = W.matrix_transpose();
        return {linear(W), linear(W.abs()), linear(Wt), linear(Wt.abs())};
    }

    /// The conv layers and their convTranspose layers of the kernel, of `outputs` outputs.
    static Reference convolution(const Tensor &K, const std::vector<int64_t> &input,
                                 const Conv2dOptions &spec, int64_t outputs) {
        const Tensor out = Tensor::zeros({outputs}),
                     in = Tensor::zeros({input[0] * input[1] * input[2]});
        return {lean::NnLayer::conv(K, out, input, spec),
                lean::NnLayer::conv(K.abs(), out, input, spec),
                lean::NnLayer::conv_transpose(K, in, input, spec),
                lean::NnLayer::conv_transpose(K.abs(), in, input, spec)};
    }

    /// The map the other way.
    Reference flipped() const { return {transposed, transposed_radii, map, radii}; }
};

/// The products of the rows with the map, its absolute values and their transposes against the
/// oracle's; + 0.0: a negative factor times a zero is -0, the oracle's sum is 0.
void aux_check_products(oracle::Random &rnd, const std::string &what, const Layer &layer,
                        const Reference &ref) {
    const Tensor x = rnd.matrix(3, layer.inputs()), y = rnd.matrix(3, layer.outputs());
    const Tensor X = x.matrix_transpose(), Y = y.matrix_transpose();
    oracle::check(what + " W x", layer.rows(x).matrix_transpose() + 0.0, aux_times(ref.map, X));
    oracle::check(what + " |W| x", layer.abs_rows(x).matrix_transpose() + 0.0,
                  aux_times(ref.radii, X));
    oracle::check(what + " W^T y", layer.rows_t(y).matrix_transpose() + 0.0,
                  aux_times(ref.transposed, Y));
    oracle::check(what + " |W|^T y", layer.abs_rows_t(y).matrix_transpose() + 0.0,
                  aux_times(ref.transposed_radii, Y));
}

/// The same for the windows side by side, one matrix per window.
void aux_check_windows(oracle::Random &rnd, const std::string &what, const Layer &layer,
                       const std::vector<Tensor> &windows) {
    const int64_t B = int64_t(windows.size()), m = windows[0].shape()[0], n = windows[0].shape()[1];
    const Tensor x = rnd.matrix(2 * B, n).reshape({B, 2, n}),
                 y = rnd.matrix(2 * B, m).reshape({B, 2, m});
    const Tensor r = layer.rows(x), ar = layer.abs_rows(x), t = layer.rows_t(y),
                 at = layer.abs_rows_t(y);
    // the columns of window w
    for (int64_t w = 0; w < B; ++w) {
        const auto part = [&](const Tensor &T) {
            return T.slice(0, w, w + 1).squeeze(0).matrix_transpose() + 0.0;
        };
        const std::string at_w = what + " window " + std::to_string(w);
        const Tensor &W = windows[std::size_t(w)], Wt = W.matrix_transpose();
        oracle::check(at_w + " W x", part(r), aux_times(W, part(x)));
        oracle::check(at_w + " |W| x", part(ar), aux_times(W.abs(), part(x)));
        oracle::check(at_w + " W^T y", part(t), aux_times(Wt, part(y)));
        oracle::check(at_w + " |W|^T y", part(at), aux_times(Wt.abs(), part(y)));
    }
}


// The tensors' own convolution --------------------------------------------------------------------

/// The products X by the tensors' own convolution against the oracle's `exact`: within `slack`
/// times the largest |x| of the row; radii are larger by that slack, which covers any order of a
/// sum.
void aux_check_native(const std::string &what, const Tensor &X, const Tensor &mine,
                      const Tensor &exact, bool radii, double slack) {
    const Tensor unit = X.abs().max(-1, true) * slack;
    const Tensor part = (mine - exact.matrix_transpose()).divide(unit);
    const double lo = part.min(0).min(0).item(), hi = part.max(0).max(0).item();
    // the products' own rounding is far below a tenth of the slack
    test::check(radii ? lo > 0.9 && hi < 1.1 : lo > -0.1 && hi < 0.1, what);
}

/// The four products of a convolution (no groups) of the matrix W by the tensors' own operation.
void aux_check_own_convolution(oracle::Random &rnd, const std::string &what, const Layer &layer,
                               const Tensor &kernel, const Tensor &W) {
    // the switch, also on the map of a residual
    Layer twice = layer;
    twice.residuals = {{-1, std::make_shared<const Layer>(layer)}};
    const Layer own = twice.native_convolution();
    const int64_t work = 4 * std::max(W.shape()[0], W.shape()[1]);
    test::check(own.work() == work, what + ", own: the work");
    test::check(own.residuals[0].map && own.residuals[0].map->work() == work,
                what + ", own: the residual's work");
    const std::vector<int64_t> &k = kernel.shape();
    const int64_t offsets = k[2] * k[3];
    // the kernel's largest mass per output and per input channel
    const Tensor mass = kernel.abs().reshape({k[0], k[1], offsets}).sum(-1);
    const double ulps = double(4 * std::max(k[0], k[1]) * offsets + 256) * machine_eps(W.dtype()),
                 out = mass.sum(1).max(0).item() * ulps, in = mass.sum(0).max(0).item() * ulps;
    const Tensor x = rnd.matrix(3, W.shape()[1]), y = rnd.matrix(3, W.shape()[0]);
    const Tensor X = x.matrix_transpose(), Y = y.matrix_transpose(), Wt = W.matrix_transpose();
    aux_check_native(what + ", own W x", x, own.rows(x), aux_times(W, X), false, out);
    aux_check_native(what + ", own |W| x", x, own.abs_rows(x), aux_times(W.abs(), X), true, out);
    aux_check_native(what + ", own W^T y", y, own.rows_t(y), aux_times(Wt, Y), false, in);
    aux_check_native(what + ", own |W|^T y", y, own.abs_rows_t(y), aux_times(Wt.abs(), Y), true,
                     in);
}

/// The matrix of the layer, its products against the oracle's layers `ref` and those of its copy by
/// Layer::to, and the sign of the least weight of its matrix W.
void aux_check_map(oracle::Random &rnd, const std::string &what, const Layer &layer,
                   const Tensor &W, const Reference &ref) {
    test::check(layer.outputs() == W.shape()[0] && layer.inputs() == W.shape()[1],
                what + ": the sizes");
    oracle::check(what + " dense", layer.dense() + 0.0,
                  aux_times(ref.map, Tensor::eye(W.shape()[1])));
    aux_check_products(rnd, what, layer, ref);
    // the copy, its bias and the map of a residual
    Layer twice = layer;
    twice.residuals = {{-1, std::make_shared<const Layer>(layer)}};
    const Layer moved = twice.to(W.dtype());
    aux_check_products(rnd, what + ", moved", moved, ref);
    test::check(moved.b.data() == layer.b.data(), what + ", moved: the bias");
    test::check(moved.residuals[0].map != nullptr, what + ", moved: the residual's map");
    if (moved.residuals[0].map) {
        aux_check_products(rnd, what + ", moved residual", *moved.residuals[0].map, ref);
    }
    const std::vector<double> w = W.data();
    const bool nonnegative = *std::min_element(w.begin(), w.end()) >= 0;
    test::check(layer.nonnegative() == nonnegative, what + ": nonnegative");
}

/// The channels and pixels of a convolution, and the input pixels that each output pixel reads:
/// those with an entry in its rows of the matrix W.
void aux_check_pixels(const std::string &what, const Layer &conv, const Tensor &W, int64_t cin,
                      int64_t cout) {
    const int64_t rows = W.shape()[0], cols = W.shape()[1], in = cols / cin, out = rows / cout;
    test::check(conv.conv_channels(false) == cin && conv.conv_channels(true) == cout,
                what + ": the channels");
    test::check(conv.conv_pixels(false) == in && conv.conv_pixels(true) == out,
                what + ": the pixels");
    const std::vector<double> w = W.data();
    for (int64_t o = 0; o < out; ++o) {
        std::vector<int64_t> reads;
        for (int64_t i = 0; i < in; ++i) {
            // the first channels stand for all: no weight is zero
            if (w[std::size_t(o * cols + i)] != 0.0) {
                reads.push_back(i);
            }
        }
        test::check(conv.conv_reads({o}) == reads, what + ": reads of " + std::to_string(o));
    }
}


// The cases ---------------------------------------------------------------------------------------

/// Matrices, convolutions, transposed convolutions and gathers with weights of both signs and with
/// none below zero, and with a single one below.
void aux_check_maps(oracle::Random &rnd) {
    Conv2dOptions padded, grouped;
    padded.pads = {1, 0, 1, 2};
    padded.dilation = {1, 2};
    grouped.groups = 2;
    // the weights: as drawn, their absolute values, and those with the last entry negative
    const auto signs = [](const Tensor &w) {
        std::vector<double> one = w.abs().data();
        one.back() = -one.back();
        return std::vector<Tensor>{w, w.abs(), Tensor::from_data(one, w.shape())};
    };
    for (const Tensor &W : signs(rnd.matrix(3, 5))) {
        aux_check_map(rnd, "matrix", Layer{W, rnd.point(3)}, W, Reference::matrix(W));
    }
    // two channels of 3 x 4 by three kernels
    for (const Tensor &K : signs(rnd.matrix(6, 4).reshape({3, 2, 2, 2}))) {
        for (const Conv2dOptions &spec : {Conv2dOptions(), padded}) {
            const Tensor W = aux_conv_matrix(K, {2, 3, 4}, spec);
            const Conv2d conv(K, rnd.point(W.shape()[0]), {2, 3, 4}, spec);
            const Reference ref = Reference::convolution(K, {2, 3, 4}, spec, W.shape()[0]);
            aux_check_map(rnd, "conv", conv, W, ref);
            aux_check_pixels("conv", conv, W, 2, 3);
            aux_check_own_convolution(rnd, "conv", conv, K, W);
            aux_check_map(rnd, "convTranspose",
                          ConvTranspose2d(K, rnd.point(W.shape()[1]), {2, 3, 4}, spec),
                          W.matrix_transpose(), ref.flipped());
        }
    }
    // stride 2, the upsampling of a generator network (kernel 4, pads 1)
    Conv2dOptions doubled, rest;
    doubled.stride = rest.stride = {2, 2};
    doubled.pads = {1, 1, 1, 1};
    for (const Tensor &K : signs(rnd.matrix(6, 16).reshape({3, 2, 4, 4}))) {
        const Tensor W = aux_conv_matrix(K, {2, 4, 6}, doubled);
        const Conv2d conv(K, rnd.point(W.shape()[0]), {2, 4, 6}, doubled);
        const Reference ref = Reference::convolution(K, {2, 4, 6}, doubled, W.shape()[0]);
        aux_check_map(rnd, "conv of stride 2", conv, W, ref);
        aux_check_pixels("conv of stride 2", conv, W, 2, 3);
        aux_check_own_convolution(rnd, "conv of stride 2", conv, K, W);
        aux_check_map(rnd, "convTranspose of stride 2",
                      ConvTranspose2d(K, rnd.point(W.shape()[1]), {2, 4, 6}, doubled),
                      W.matrix_transpose(), ref.flipped());
    }
    // the last row and column of the larger image unread: an output padding of 1
    const Tensor Kr = rnd.matrix(4, 9).reshape({2, 2, 3, 3});
    const Tensor Wr = aux_conv_matrix(Kr, {2, 6, 4}, rest);
    aux_check_map(rnd, "convTranspose with an output padding",
                  ConvTranspose2d(Kr, rnd.point(Wr.shape()[1]), {2, 6, 4}, rest),
                  Wr.matrix_transpose(),
                  Reference::convolution(Kr, {2, 6, 4}, rest, Wr.shape()[0]).flipped());
    // two groups of one channel each
    const Tensor K = rnd.matrix(4, 4).reshape({4, 1, 2, 2});
    const Tensor W = aux_conv_matrix(K, {2, 3, 3}, grouped);
    aux_check_map(rnd, "conv of groups", Conv2d(K, rnd.point(W.shape()[0]), {2, 3, 3}, grouped), W,
                  Reference::convolution(K, {2, 3, 3}, grouped, W.shape()[0]));
    // gathers: input 1 read by three outputs, input 0 by none, two outputs that read no input
    const std::vector<int64_t> index{1, -1, 3, 1, 2, -1, 1};
    for (const Tensor &f : signs(rnd.point(7))) {
        const Tensor reads = aux_gather_matrix(index, 4, f.data());
        aux_check_map(rnd, "gather", Gather(index, 4, rnd.point(7), f), reads,
                      Reference::matrix(reads));
    }
    const Tensor ones = aux_gather_matrix(index, 4, std::vector<double>(7, 1.0));
    aux_check_map(rnd, "gather without factors", Gather(index, 4, rnd.point(7)), ones,
                  Reference::matrix(ones));
}

/// The windows of a convolution and of a gather against the parts of their matrices.
void aux_check_all_windows(oracle::Random &rnd) {
    // a padded convolution of 2 x 3 x 3: two windows of two output pixels, the inputs they read
    Conv2dOptions padded;
    padded.pads = {1, 1, 0, 0};
    const Tensor K = rnd.matrix(3, 8).reshape({3, 2, 2, 2});
    const Tensor W = aux_conv_matrix(K, {2, 3, 3}, padded);
    const Conv2d conv(K, rnd.point(W.shape()[0]), {2, 3, 3}, padded);
    const std::vector<int64_t> o1{0, 4}, o2{8, -1}, i1{0, 1, 3, 4}, i2{4, 5, 7, 8};
    // the lists of the two windows after one another
    const Layer windows = priv_conv_windows(conv, {0, 4, 8, -1}, 2, {0, 1, 3, 4, 4, 5, 7, 8}, 4);
    aux_check_windows(rnd, "conv", windows,
                      {aux_window(W, o1, i1, 3, 2), aux_window(W, o2, i2, 3, 2)});
    // a gather per window, an input read twice and an output that reads none
    const std::vector<double> ones(3, 1.0);
    aux_check_windows(
        rnd, "gather", priv_gather_windows({1, 1, 0, 2, -1, 3}, 3, 4, K),
        {aux_gather_matrix({1, 1, 0}, 4, ones), aux_gather_matrix({2, -1, 3}, 4, ones)});
}

/// The shapes (channels, height, width) of a convolution of 2 x 3 x 4 by three kernels 2 x 2, of
/// its transpose and of a matrix, and the entries per row of the largest intermediate of a product.
void aux_check_sizes(oracle::Random &rnd) {
    using Shape = std::vector<int64_t>;
    const Tensor K = rnd.matrix(3, 8).reshape({3, 2, 2, 2});
    const Conv2d conv(K, rnd.point(18), {2, 3, 4});
    const ConvTranspose2d back(K, rnd.point(24), {2, 3, 4});
    const Layer matrix{rnd.matrix(3, 5), rnd.point(3)};
    test::check(conv.shape(false) == Shape{2, 3, 4} && conv.shape(true) == Shape{3, 2, 3},
                "conv: the shapes");
    test::check(back.shape(false) == Shape{3, 2, 3} && back.shape(true) == Shape{2, 3, 4},
                "convTranspose: the shapes");
    test::check(matrix.shape(false) == Shape{5} && matrix.shape(true) == Shape{3},
                "matrix: the shapes");
    // 2 channels, 12 input pixels, each read at up to 4 places of the kernel
    test::check(conv.work() == 2 * 12 * 4 && back.work() == 2 * 12 * 4, "conv: the work");
    test::check(matrix.work() == 5, "matrix: the work");
    // 4 inputs, each read by up to 3 outputs
    test::check(Gather({1, 1, 1, 2, 0}, 4, rnd.point(5)).work() == 4 * 3, "gather: the work");
}

/// The inputs that a convolution, its transpose and a gather refuse.
void aux_check_refusals(oracle::Random &rnd) {
    const Layer matrix{rnd.matrix(3, 5), rnd.point(3)};
    test::check(test::raises([&] { matrix.conv_reads({0}); }, Error::wrong_value),
                "the reads of a matrix");
    const Error::Id wrong = Error::wrong_input_in_constructor;
    const Tensor K = rnd.matrix(3, 8).reshape({3, 2, 2, 2});
    // the bias has one entry per output
    test::check(test::raises([&] { Conv2d(K, rnd.point(11), {2, 3, 3}); }, wrong), "conv: bias");
    test::check(test::raises([&] { ConvTranspose2d(K, rnd.point(17), {2, 3, 3}); }, wrong),
                "convTranspose: bias");
    test::check(test::raises([&] { Gather({0, 1}, 2, rnd.point(3)); }, wrong), "gather: bias");
    test::check(test::raises([&] { Gather({0, 1}, 2, rnd.point(2), rnd.point(1)); }, wrong),
                "gather: factors");
    // the index within the inputs, the channels of the kernel, an output with a pixel
    test::check(test::raises([&] { Gather({0, 2}, 2, rnd.point(2)); }, wrong), "gather: index");
    test::check(test::raises([&] { Conv2d(K, rnd.point(12), {3, 3, 3}); }, wrong),
                "conv: channels");
    test::check(test::raises([&] { Conv2d(K, rnd.point(12), {2, 1, 3}); }, wrong),
                "conv: no output pixel");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.evaluate")) {
        return 0;
    }
    // the products of the maps and of their windows, on the matrices that the test writes
    if (oracle::serves("nnLayer.evaluateZonotope")) {
        oracle::run("nnLayer.evaluateZonotope", [](oracle::Random &rnd) {
            aux_check_maps(rnd);
            aux_check_all_windows(rnd);
            aux_check_sizes(rnd);
            aux_check_refusals(rnd);
        });
    }

    // the networks of these layers
    oracle::run("neuralNetwork.evaluate", [&](oracle::Random &rnd) {
        // a dense network: relu, then the identity
        const Zonotope Z(rnd.point(3) * 2.0, rnd.matrix(3, 4).matrix_transpose());
        const Tensor W1 = rnd.matrix(5, 3), b1 = rnd.point(5), W2 = rnd.matrix(2, 5),
                     b2 = rnd.point(2);
        const NeuralNetwork dense({{W1, b1}, ReLU(), {W2, b2}});
        const std::vector<lean::NnLayer> dl{lean::NnLayer::linear(W1, b1), lean::NnLayer::relu(),
                                            lean::NnLayer::linear(W2, b2)};
        oracle::check("dense relu", aux_batch(dense, Z),
                      aux_without_bias(lean::evaluate_network(dl, lean::Zonotope(Z), "singh"), 4,
                                       dl, {5, 5, 2}));
        // the squares and signs of a layer each
        const Tensor W3 = rnd.matrix(3, 3), b3 = rnd.point(3);
        for (const bool square : {true, false}) {
            const NeuralNetwork nn({{W3, b3}, square ? AnyLayer(Square()) : AnyLayer(Sign())});
            const std::vector<lean::NnLayer> ls{lean::NnLayer::linear(W3, b3),
                                                square ? lean::NnLayer::square()
                                                       : lean::NnLayer::sign()};
            oracle::check(square ? "square" : "sign", aux_batch(nn, Z),
                          aux_without_bias(lean::evaluate_network(ls, lean::Zonotope(Z), "singh"),
                                           4, ls, {3, 3}));
        }
        // a convolution of a 1 x 4 x 4 input by two 2 x 2 kernels, relu, then a linear layer
        const Zonotope X(rnd.point(16) * 2.0, rnd.matrix(16, 3).matrix_transpose());
        const Tensor K = rnd.matrix(2, 4), bc = rnd.point(18), W4 = rnd.matrix(3, 18),
                     b4 = rnd.point(3);
        const NeuralNetwork cnn(
            {Conv2d(K.reshape({2, 1, 2, 2}), bc, {1, 4, 4}, {}), ReLU(), {W4, b4}});
        const std::vector<lean::NnLayer> cl{
            lean::NnLayer::conv(K.reshape({2, 1, 2, 2}), bc, {1, 4, 4}, {}), lean::NnLayer::relu(),
            lean::NnLayer::linear(W4, b4)};
        oracle::check("conv relu", aux_batch(cnn, X),
                      aux_without_bias(lean::evaluate_network(cl, lean::Zonotope(X), "singh"), 3,
                                       cl, {18, 18, 3}));
        // a ConvTranspose of 2 x 3 x 3: at stride 1 onto 4 x 4, and doubled (kernel 4, pads 1)
        for (const int64_t stride : {1, 2}) {
            const int64_t k = 2 * stride, side = stride == 1 ? 4 : 6, m = 3 * side * side;
            Conv2dOptions spec;
            spec.stride = {stride, stride};
            if (stride == 2) {
                spec.pads = {1, 1, 1, 1};
            }
            const Zonotope T(rnd.point(18), rnd.matrix(18, 3).matrix_transpose());
            const Tensor Kt = rnd.matrix(2, 3 * k * k).reshape({2, 3, k, k}), bt = rnd.point(m),
                         W5 = rnd.matrix(2, m), b5 = rnd.point(2);
            const NeuralNetwork ct(
                {ConvTranspose2d(Kt, bt, {3, side, side}, spec), ReLU(), {W5, b5}});
            const std::vector<lean::NnLayer> tl{
                lean::NnLayer::conv_transpose(Kt, bt, {3, side, side}, spec), lean::NnLayer::relu(),
                lean::NnLayer::linear(W5, b5)};
            oracle::check("convTranspose relu, stride " + std::to_string(stride), aux_batch(ct, T),
                          aux_without_bias(lean::evaluate_network(tl, lean::Zonotope(T), "singh"),
                                           3, tl, {m, m, 2}));
        }
        // a reshape (a gather) is the linear layer of its permutation matrix
        const Zonotope S(rnd.point(6) * 2.0, rnd.matrix(6, 3).matrix_transpose());
        const std::vector<int64_t> index{0, 3, 1, 4, 2, 5};
        const Tensor P = aux_gather_matrix(index, 6, std::vector<double>(6, 1.0));
        const NeuralNetwork rs({Gather(index, 6, Tensor::zeros({6})), ReLU()});
        const std::vector<lean::NnLayer> rl{lean::NnLayer::linear(P, Tensor::zeros({6})),
                                            lean::NnLayer::relu()};
        oracle::check("reshape relu", aux_batch(rs, S),
                      aux_without_bias(lean::evaluate_network(rl, lean::Zonotope(S), "singh"), 3,
                                       rl, {6, 6}));
    });
    return test::finish("lean nn batch");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_lean_nn_crown_windows - CROWN's layer bounds on the neurons' windows against CORALean
//
// Chains of two to four convolutions (strides, dilations, pads, groups) with ReLUs between them,
// bit for bit on lean: priv_window_bounds, each neuron of a layer on the net of its receptive
// field, against neuralNetwork.windowBounds; the bounds of every layer by priv_crown_bounds with
// its windows against neuralNetwork.crownBounds with `windows` on the convolutions' matrices.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/crown_windows
// ORACLE: coracpp/neuralNetwork/conv_windows

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "nn/layer/private/priv_windows.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kStep = 0.25;
constexpr int64_t kBytes = int64_t(1) << 30;

/// The value with -0 as 0.
Tensor aux_zero(const Tensor &x) { return x + 0.0; }

/// The entries as a column on the wire.
Json aux_column(const Tensor &T) { return lean::Tensor(T.reshape({T.numel(), 1})).to_json(); }


// The chains --------------------------------------------------------------------------------------

/// A convolution's outputs, kernel and options.
struct Spec {
    int64_t channels = 1, height = 1, width = 1;
    Conv2dOptions options;
};

/// A chain of convolutions, its propagation over the interval (x, r) (1, n), and each layer in the
/// oracle's forms: the convolution and its matrix, with the record's bounds.
struct Chain {
    ZonoNet net;
    Tensor x, r;
    ZonoPropagation out;
    std::vector<Json> convs, matrices;
    std::string dtype;
};

/// The chain of the layers on an input image (channels, height, width) of random numbers.
Chain aux_chain(oracle::Random &rnd, std::vector<int64_t> image, const std::vector<Spec> &specs) {
    const std::vector<int64_t> input = image;
    std::vector<Layer> layers;
    std::vector<Json> convs, matrices;
    for (const Spec &s : specs) {
        // the kernel (out, in / groups, height, width) and the size of the output
        const Conv2dOptions &o = s.options;
        const int64_t in = image[0] / o.groups;
        const Tensor K = rnd.matrix(s.channels, in * s.height * s.width) * 0.5;
        const auto size = [](int64_t n, int64_t pads, int64_t kernel, int64_t dilation,
                             int64_t stride) {
            return (n + pads - dilation * (kernel - 1) - 1) / stride + 1;
        };
        const std::vector<int64_t> to{
            s.channels, size(image[1], o.pads[0] + o.pads[2], s.height, o.dilation[0], o.stride[0]),
            size(image[2], o.pads[1] + o.pads[3], s.width, o.dilation[1], o.stride[1])};
        const Tensor b = rnd.point(to[0] * to[1] * to[2]) * 0.2;
        layers.push_back(Conv2d(K.reshape({s.channels, in, s.height, s.width}), b, image, o));
        // the oracle's convolution
        const auto ints = [](const auto &v) {
            Json list = Json::array();
            for (const int64_t i : v) {
                list.push(Json(i));
            }
            return list;
        };
        convs.push_back(Json::object()
                            .set("kind", "conv")
                            .set("kernel", lean::Tensor(K).to_json())
                            .set("kshape", ints(std::vector<int64_t>{s.height, s.width}))
                            .set("input", ints(image))
                            .set("stride", ints(o.stride))
                            .set("dilation", ints(o.dilation))
                            .set("pads", ints(o.pads))
                            .set("groups", Json(o.groups))
                            .set("b", aux_column(b)));
        matrices.push_back(Json::object()
                               .set("kind", "linear")
                               .set("W", lean::Tensor(layers.back().dense()).to_json())
                               .set("b", aux_column(b)));
        image = to;
    }
    // the propagation, whose record has the bounds of every layer but the last
    std::vector<Activation> act(layers.size(), Activation::relu);
    act.back() = Activation::identity;
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, act);
    const int64_t n = input[0] * input[1] * input[2];
    Chain c{ZonoNet(nn, kInf, kInf, "singh", "length"),
            rnd.matrix(1, n) * 0.5,
            rnd.matrix(1, n).abs() * 0.3,
            {},
            convs,
            matrices,
            lean::Tensor(rnd.vector(1)).dtype()};
    const ZonoInput in = c.net.input_zonotope(c.x, c.r);
    c.out = c.net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    return c;
}

/// The request over the chain's interval on the layers, with Adam's constants for the steps.
std::vector<lean::Operand> aux_request(const Chain &c, const Json &layers, int64_t steps) {
    std::vector<double> p1, p2;
    for (int64_t t = 1; t <= steps; ++t) {
        p1.push_back(std::pow(0.9, double(t)));
        p2.push_back(std::pow(0.999, double(t)));
    }
    std::vector<lean::Operand> args{{"layers", lean::Wire(layers, c.dtype)},
                                    {"x", lean::Wire(aux_column(c.x), c.dtype)},
                                    {"r", lean::Wire(aux_column(c.r), c.dtype)}};
    if (steps > 0) {
        args.insert(args.end(), {{"steps", steps},
                                 {"step", kStep},
                                 {"beta1_pow", lean::Tensor(Tensor::from_data(p1, {steps, 1}))},
                                 {"beta2_pow", lean::Tensor(Tensor::from_data(p2, {steps, 1}))},
                                 {"adam_floor", numerics::kAdamEpsilon}});
    }
    return args;
}


// The bounds on the windows -----------------------------------------------------------------------

/// Every neuron of layer k on its window, at the record's bounds of the layers before: CORA.cpp's
/// for a budget of all windows at once and of a few.
void aux_check_windows(const std::string &what, const Chain &c, std::size_t k, int64_t steps) {
    // the bounds and the start of the slopes of the layers before
    ZonoBounds bounds;
    bounds.l.resize(c.net.W.size());
    bounds.u.resize(c.net.W.size());
    std::vector<Tensor> start(c.net.W.size());
    Json layers = Json::array(), windows = Json::array();
    for (std::size_t j = 0; j <= k; ++j) {
        Json conv = c.convs[j];
        if (j < k) {
            const ZonoLayerRecord &rec = c.out.layers[j];
            bounds.l[j] = rec.l;
            bounds.u[j] = rec.u;
            start[j] = rec.u.greater(rec.l.negative());
            conv.set("l", aux_column(rec.l)).set("u", aux_column(rec.u));
        }
        layers.push(conv);
    }
    // every pixel with every channel but its own number's, so that windows differ in their rows
    const int64_t C = c.net.maps[k].conv_channels(true), P = c.net.maps[k].conv_pixels(true);
    std::vector<int64_t> idx;
    for (int64_t p = 0; p < P; ++p) {
        Json channels = Json::array();
        for (int64_t g = 0; g < C; ++g) {
            if (C == 1 || g != p % C) {
                channels.push(Json(g));
                idx.push_back(g * P + p);
            }
        }
        windows.push(Json::object().set("pixel", Json(p)).set("channels", channels));
    }
    std::vector<lean::Operand> args = aux_request(c, layers, steps);
    args.push_back({"windows", lean::Wire(windows, "")});
    const lean::Reply reply = lean::ask("neuralNetwork.windowBounds", args);
    std::vector<double> lower(std::size_t(C * P), -kInf), upper(std::size_t(C * P), kInf);
    // the oracle's bounds at their neurons
    const auto place = [&](const char *key, std::vector<double> &to) {
        std::size_t at = 0;
        for (const lean::Tensor &w : reply.get<std::vector<lean::Tensor>>(key)) {
            for (const double v : w.gather().data()) {
                to[std::size_t(idx[at++])] = v;
            }
        }
        test::check(at == idx.size(), what + ": a bound per neuron");
    };
    place("lower", lower);
    place("upper", upper);
    for (const int64_t bytes : {kBytes, int64_t(1)}) {
        Tensor l = Tensor::from_data(std::vector<double>(std::size_t(C * P), -kInf), {1, C * P});
        Tensor u = l.negative();
        std::map<std::string, double> stats;
        const std::vector<int64_t> left = priv_window_bounds(
            c.net, bounds, start, k, c.x, c.r, idx, l, u, steps, kStep, bytes, kInf, kInf, &stats);
        const std::string at = what + (bytes == 1 ? ", one window at a time" : "");
        test::check(left.empty(), at + ": every neuron is bounded");
        oracle::check(at + ": l", l, Tensor::from_data(lower, {1, C * P}));
        oracle::check(at + ": u", u, Tensor::from_data(upper, {1, C * P}));
    }
}

/// The bounds of every layer from the record's, on the windows and on the whole layers.
void aux_check_layers(const std::string &what, const Chain &c, int64_t steps) {
    Json layers = Json::array();
    const std::size_t L = c.matrices.size();
    for (std::size_t k = 0; k < L; ++k) {
        layers.push(c.matrices[k]);
        if (k + 1 < L) {
            const ZonoLayerRecord &rec = c.out.layers[k];
            layers.push(Json::object()
                            .set("kind", "relu")
                            .set("l", aux_column(rec.l))
                            .set("u", aux_column(rec.u)));
        }
    }
    // the oracle's bounds on the windows of the matrices, and CORA.cpp's of the convolutions
    std::vector<lean::Operand> args = aux_request(c, layers, steps);
    args.push_back({"windows", true});
    const std::vector<lean::Reply> lean =
        lean::ask("neuralNetwork.crownBounds", args).list("layers");
    test::check(lean.size() + 1 == L, what + ": bounds of every ReLU layer");
    const ZonoBounds mine = priv_crown_bounds(c.out, c.net, c.x, c.r, steps, kStep, kBytes, kInf,
                                              false, nullptr, false, 1.0, kInf, true);
    double closer = 0;
    for (std::size_t k = 0; k < lean.size(); ++k) {
        const std::string at = what + ", layer " + std::to_string(k);
        const Tensor l = lean[k].get<lean::Tensor>("l").gather().reshape(mine.l[k].shape());
        const Tensor u = lean[k].get<lean::Tensor>("u").gather().reshape(mine.u[k].shape());
        oracle::check(at + ": l", aux_zero(mine.l[k]), aux_zero(l));
        oracle::check(at + ": u", aux_zero(mine.u[k]), aux_zero(u));
        closer += l.greater(c.out.layers[k].l).sum().item();
    }
    test::check(L < 3 || closer > 0, what + ": CROWN's bounds are closer somewhere");
}

/// Which networks have windows: a chain of convolutions with ReLUs between them. A residual, a
/// layer that reads an earlier one, another activation or a matrix sends a layer to the passes over
/// the whole layers (the oracle takes chains alone, so this has no number of its own).
void aux_check_windowable(oracle::Random &rnd) {
    // convolutions that keep the image's size; the third layer's windows are asked for
    const auto layers = [&] {
        std::vector<Layer> list;
        list.reserve(4);
        for (int k = 0; k < 4; ++k) {
            list.push_back(Conv2d(rnd.matrix(1, 9).reshape({1, 1, 3, 3}), rnd.point(9), {1, 3, 3},
                                  {{1, 1}, {1, 1}, {1, 1, 1, 1}, 1}));
        }
        return list;
    };
    const auto windowable = [](const std::vector<Layer> &list, Activation first) {
        const NeuralNetwork nn(cora::nn::detail::Pairs{}, list,
                               {first, Activation::relu, Activation::relu, Activation::identity});
        return priv_windowable(ZonoNet(nn, kInf, kInf, "singh", "length"), 2);
    };
    // the chain, then one change each
    test::check(windowable(layers(), Activation::relu), "windows: a chain of convolutions");
    test::check(!windowable(layers(), Activation::identity), "windows: no ReLU between");
    std::vector<Layer> list = layers();
    list[1].residuals = {{-1, nullptr}};
    test::check(!windowable(list, Activation::relu), "windows: a residual");
    list = layers();
    list[2].source = 0;
    list[3].residuals = {{1, nullptr}}; // the last layer reads the second
    test::check(!windowable(list, Activation::relu), "windows: an earlier layer's output");
    list = layers();
    list[0] = Layer{list[0].dense(), list[0].b};
    test::check(!windowable(list, Activation::relu), "windows: a matrix");
}

/// The transpose of the windows' convolution: lean multiplies by the matrix, the other backends
/// fold the patches back onto the pixels. On eighths both are exact, so they are the same bits.
void aux_check_transpose(oracle::Random &rnd) {
    const auto eighths = [&](std::size_t n) {
        std::vector<double> v(n);
        for (double &x : v) {
            x = std::floor(rnd.uniform(1.0, 9.0)) / 8;
        }
        return v;
    };
    // 2 x 2 kernels on 4 x 4 pixels: a window of two neighbors, which read 6, and one of one pixel
    const std::vector<double> kernel = eighths(24), rows = eighths(12);
    const std::vector<int64_t> out_pixels{0, 1, 5, -1};
    const auto transpose = [&](const std::string &backend) {
        const BackendScope scope(backend);
        const Layer conv = Conv2d(Tensor::from_data(kernel, {3, 2, 2, 2}), Tensor::zeros({27}),
                                  {2, 4, 4}, Conv2dOptions{});
        std::vector<int64_t> in_pixels = conv.conv_reads({0, 1}), second = conv.conv_reads({5});
        second.resize(in_pixels.size(), -1);
        const auto width = int64_t(in_pixels.size());
        in_pixels.insert(in_pixels.end(), second.begin(), second.end());
        return priv_conv_windows(conv, out_pixels, 2, in_pixels, width)
            .rows_t(Tensor::from_data(rows, {2, 6}))
            .data();
    };
    test::check(transpose("lean") == transpose("eigen"), "windows: the transpose by its folds");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the chains: plain, with strides and pads, and with dilation and groups
    const auto chains = [](oracle::Random &rnd) {
        const Spec plain{2, 2, 2, {}}, last{1, 2, 2, {}};
        const Spec wide{3, 3, 3, {{2, 1}, {1, 1}, {1, 0, 1, 2}, 1}};
        const Spec split{4, 2, 2, {{1, 1}, {1, 2}, {0, 1, 1, 1}, 2}};
        return std::vector<Chain>{aux_chain(rnd, {1, 4, 4}, {plain, last}),
                                  aux_chain(rnd, {1, 5, 4}, {wide, plain, last}),
                                  aux_chain(rnd, {2, 4, 4}, {split, plain, split, last})};
    };
    // each layer's windows, then the bounds of all layers
    oracle::run("neuralNetwork.windowBounds", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        for (const Chain &c : chains(rnd)) {
            for (std::size_t k = 1; k < c.convs.size(); ++k) {
                for (const int64_t steps : {0, 2}) {
                    aux_check_windows(std::to_string(c.convs.size()) + " convolutions, layer " +
                                          std::to_string(k) + ", " + std::to_string(steps) +
                                          " steps",
                                      c, k, steps);
                }
            }
        }
    });
    oracle::run("neuralNetwork.crownBounds", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        // two checks without the oracle, then the layers' bounds
        aux_check_windowable(rnd);
        aux_check_transpose(rnd);
        for (const Chain &c : chains(rnd)) {
            for (const int64_t steps : {0, 2}) {
                aux_check_layers(std::to_string(c.convs.size()) + " convolutions, " +
                                     std::to_string(steps) + " steps",
                                 c, steps);
            }
        }
    });
    return test::finish("CROWN's bounds on the neurons' windows against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_neural_network_verify_overflow - verify on networks whose bounds leave the float range
//
// Small networks with finite float64 weights whose zonotopes overflow, each with an unsafe set that
// a known input reaches: no strategy may answer "unsat", whatever becomes of an infinite bound or
// one that is not a number. The networks are dense, residual, max pooling and convolutional ones;
// the strategies include the presets' remembered splits, relu-bab and CROWN's windows. The
// conzonotope refinement counts such children (nonfinite_children) instead of taking them as empty,
// and it ends. A set that has no lines (exp) and a batch cut off by the time stay open. The same
// networks with small weights, and an unsafe set out of reach, are still verified.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify takes a child that is not a number as empty

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/max_pool2d.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

// seconds per verify: an open search ends by its iterations, the attack takes the rest
constexpr double kOpen = 0.2, kDecided = 20;
constexpr int64_t kIterations = 20;

/// One affine map with zero bias, and what follows it.
struct Map {
    Vec W;
    int64_t rows, cols;
    Activation act;
};

/// A network, its input interval and the unsafe set A y <= b with an input that reaches it.
struct Case {
    std::string name;
    std::vector<Map> maps;
    Vec lo, hi, A, b;
    /// A network with layers of its own (instead of the maps), from its large weight.
    std::function<NeuralNetwork(double)> build = {};
    double big = 1e308;
};

/// The output weights of 3 big + x from the four values (x, 1, 1, 1), at the first of each group.
Tensor aux_cancelling(double big, int64_t group) {
    Vec w(std::size_t(4 * group), 0.0);
    w[0] = 1;
    w[std::size_t(group)] = big;
    w[std::size_t(2 * group)] = big;
    w[std::size_t(3 * group)] = -1.7 * big;
    return Tensor::from_data(w, {1, 4 * group});
}

/// The four values (x_1, 1, 1, 1) of 2 inputs, each repeated `group` times.
Layer aux_four(int64_t group) {
    Vec W(std::size_t(8 * group), 0.0), b(std::size_t(4 * group), 0.0);
    for (int64_t i = 0; i < 4 * group; ++i) {
        W[std::size_t(2 * i)] = i < group ? 1 : 0;
        b[std::size_t(i)] = i < group ? 0 : 1;
    }
    return {Tensor::from_data(W, {4 * group, 2}), Tensor::from_data(b, {4 * group})};
}

/// The same four values, and a skip of x_1 to the output.
NeuralNetwork aux_residual_network(double big) {
    Layer out{aux_cancelling(big, 1), Tensor({0.0})};
    out.residuals = {{-1, std::make_shared<Layer>(Layer{Tensor({{1.0, 0.0}}), Tensor({0.0})})}};
    return {
        cora::nn::detail::Pairs{}, {aux_four(1), out}, {Activation::relu, Activation::identity}};
}

/// The same four values as the maxima of four 2 x 2 windows.
NeuralNetwork aux_pool_network(double big) {
    const Layer out{aux_cancelling(big, 1), Tensor({0.0})};
    return NeuralNetwork({aux_four(4), ReLU(), MaxPool2d({2, 2}, {4, 2, 2}), out});
}

/// The same four values as the channels of two convolutions on a 2 x 2 image.
NeuralNetwork aux_conv_network(double big) {
    const Tensor K = Tensor::from_data({1, 0, 0, 0}, {4, 1, 1, 1});
    Vec I(16, 0.0), one(16, 1.0);
    std::fill(one.begin(), one.begin() + 4, 0.0);
    for (std::size_t c = 0; c < 4; ++c) {
        I[5 * c] = 1;
    }
    const Conv2d first(K, Tensor::from_data(one, {16}), {1, 2, 2}, {});
    const Conv2d second(Tensor::from_data(I, {4, 4, 1, 1}), Tensor::from_data(Vec(16, 0.0), {16}),
                        {4, 2, 2}, {});
    const Layer out{aux_cancelling(big, 4), Tensor({0.0})};
    return NeuralNetwork({first, ReLU(), second, ReLU(), out});
}

NeuralNetwork aux_network(const Case &c) {
    // a network of its own
    if (c.build) {
        return c.build(c.big);
    }

    // the maps as layers with zero bias
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    for (const Map &m : c.maps) {
        layers.push_back({Tensor::from_data(m.W, {m.rows, m.cols}),
                          Tensor::from_data(Vec(std::size_t(m.rows), 0.0), {m.rows})});
        acts.push_back(m.act);
    }
    return {cora::nn::detail::Pairs{}, layers, acts};
}

NnProperty aux_property(const Case &c) {
    const auto n = int64_t(c.lo.size()), K = int64_t(c.b.size());
    // one case, one polytope
    NnProperty p;
    p.lo = Tensor::from_data(c.lo, {1, n});
    p.hi = Tensor::from_data(c.hi, {1, n});
    p.A = Tensor::from_data(c.A, {1, K, int64_t(c.A.size()) / K});
    p.b = Tensor::from_data(c.b, {1, K});
    p.poly_case = {0};
    return p;
}

/// Every bounding and refinement, both orders of the Fourier-Motzkin elimination.
std::vector<std::pair<std::string, NnVerifyOptions>> aux_strategies() {
    std::vector<std::pair<std::string, NnVerifyOptions>> s;
    s.emplace_back("zonotope", NnVerifyOptions{});
    s.emplace_back("conzonotope", cora_vnncomp_options("overflow"));
    NnVerifyOptions order = cora_vnncomp_options("overflow");
    order.fourier_motzkin_order = "coralean";
    s.emplace_back("conzonotope coralean", order);
    // the root check by one unrecorded zonotope, and the dual certificate
    NnVerifyOptions root = vnncomp_options("overflow");
    root.lean_root_check = true;
    root.dual_certificate = true;
    s.emplace_back("lean root", root);
    // the other refinements
    for (const std::string method : {"naive", "crown-bab", "relu-bab"}) {
        NnVerifyOptions o = vnncomp_options("overflow");
        o.refinement_method = method;
        s.emplace_back(method, o);
    }
    // the presets' proven paths: graphs, remembered neuron splits, relu-bab, CROWN's windows
    NnVerifyOptions graphs = vnncomp_options("linearizenn");
    s.emplace_back("graph preset", graphs);
    graphs.num_neuron_splits = 1;
    s.emplace_back("remembered neuron splits", graphs);
    s.emplace_back("relu-bab preset", vnncomp_options("relusplitter"));
    s.emplace_back("CROWN's windows", vnncomp_options("challenging_certified_training"));
    for (auto &[name, o] : s) {
        o.max_verif_iter = kIterations;
    }
    return s;
}

/// Finite networks that overflow: x (or x_1) = 0.12 reaches each unsafe set.
std::vector<Case> aux_cases() {
    const Activation id = Activation::identity, relu = Activation::relu;
    const Vec row = {-1, 1}, between = {-1e307, 1.5e307};
    return {
        // the generator 4e308 overflows
        {"generator", {{{1e308}, 1, 1, id}}, {-4}, {4}, row, between},
        // the same before a ReLU, and only behind one
        {"before a ReLU",
         {{{1e308, -1e308}, 2, 1, relu}, {{1, 0}, 1, 2, id}},
         {-4},
         {4},
         row,
         between},
        {"behind a ReLU",
         {{{1e200, -1e200}, 2, 1, relu}, {{1e108, -1e108}, 1, 2, id}},
         {-4},
         {4},
         row,
         between},
        // the center overflows on the way to 3e307 + x_1, also in front of a ReLU
        {"center",
         {{{1, 1e308, 1e308, -1.7e308}, 1, 4, id}},
         {0, 1, 1, 1},
         {1, 1, 1, 1},
         {1},
         {5e307}},
        {"center before a ReLU",
         {{{1, 1e308, 1e308, -1.7e308, 1, 0, 0, 0}, 2, 4, relu}, {{1, 1}, 1, 2, id}},
         {0, 1, 1, 1},
         {1, 1, 1, 1},
         {1},
         {5e307}},
        // the same behind a skip connection, a max pooling and convolutions
        {"residual network", {}, {0, 0}, {1, 1}, {1}, {5e307}, aux_residual_network},
        {"max pooling", {}, {0, 0}, {1, 1}, {1}, {5e307}, aux_pool_network},
        {"convolutions", {}, {0, 0, 0, 0}, {1, 1, 1, 1}, {1}, {5e307}, aux_conv_network},
    };
}

/// No strategy verifies an unsafe set that is reached, and the search ends.
void overflowing_cases() {
    for (const Case &c : aux_cases()) {
        const NeuralNetwork net = aux_network(c);
        for (const auto &[name, o] : aux_strategies()) {
            const NnVerifyResult r = net.verify(aux_property(c), kOpen, o);
            check(r.status != "unsat", c.name + ", " + name + ": reached, so not unsat");
        }
    }
}

/// The refinement counts the children that are not a number, takes none as empty and leaves them.
void nonfinite_children() {
    const Case c = aux_cases().front();
    for (const std::string order : {"cora", "coralean"}) {
        NnVerifyOptions o = cora_vnncomp_options("overflow");
        o.fourier_motzkin_order = order;
        o.max_verif_iter = kIterations;
        const NnVerifyResult r = aux_network(c).verify(aux_property(c), 1.0, o);
        const auto count = [&](const std::string &key) {
            const auto at = r.stats.find(key);
            return at == r.stats.end() ? 0.0 : at->second;
        };
        check(count("nonfinite_children") > 0, order + ": the children are counted");
        check(count("empty_children") == 0, order + ": none of them is empty");
        check(count("iterations") < double(kIterations), order + ": none is refined again");
    }
}

/// Children cut into eight pieces, where a row of the unsafe set is infinite: it bounds nothing. At
/// d / inf = 0 it would leave the pieces beside x = 0 only, and the set at x in [1, 1.7] is lost.
void infinite_rows() {
    const Case c{"rows",           {{{1e308}, 1, 1, Activation::identity}}, {-4}, {4}, {-1, 1},
                 {-1e308, 1.7e308}};
    for (const std::string order : {"cora", "coralean"}) {
        NnVerifyOptions o = cora_vnncomp_options("overflow");
        o.fourier_motzkin_order = order;
        o.falsification_order = "bound-first";
        o.bab_falsification_method = "center";
        o.max_verif_iter = kIterations;
        o.num_splits = 8;
        o.num_dimensions = 1;
        const NnVerifyResult r = aux_network(c).verify(aux_property(c), 1.0, o);
        check(r.status != "unsat", order + ": an infinite row bounds nothing");
    }
}

/// A set whose propagation has no lines, exp beyond the float range, stays open: not verified,
/// though no set is left in the queue.
void out_of_range() {
    const NeuralNetwork net(
        {{Tensor({{1.0}}), Tensor({0.0})}, Exp(), {Tensor({{1.0}}), Tensor({0.0})}});
    // y = exp(x) <= 2 is reached at x = 0, and by no center of the interval
    const Case c{"exp", {}, {-1000}, {1001}, {1, -1}, {2, -0.5}};
    NnVerifyOptions o = cora_vnncomp_options("overflow");
    o.falsification_order = "bound-first";
    o.max_verif_iter = kIterations;
    const NnVerifyResult r = net.verify(aux_property(c), kOpen, o);
    check(r.stats.count("out_of_range_sets") > 0, "exp: a set beyond the float range is counted");
    check(r.status != "unsat", "exp: such a set is not verified");
}

/// A run that ends within a batch verifies nothing: at every time limit up to that of a full batch
/// an unsafe set that is reached is not "unsat".
void out_of_time() {
    // y = |x_1| + ... + |x_n| by 2 n ReLUs and more of them that cancel: slow, and open at the root
    const int64_t n = 60, m = 8 * n;
    Vec W(std::size_t(m * n), 0.0), w(std::size_t(m), 0.0);
    for (int64_t i = 0; i < m; ++i) {
        W[std::size_t(i * n + i % n)] = (i / n) % 2 == 0 ? 1.0 : -1.0;
        w[std::size_t(i)] = i < 2 * n ? 1.0 : (i / n) % 4 < 2 ? 0.5 : -0.5;
    }
    const NeuralNetwork net({{Tensor::from_data(W, {m, n}), Tensor::zeros({m})},
                             ReLU(),
                             {Tensor::from_data(w, {1, m}), Tensor::zeros({1})}});
    const Case c{"time", {}, Vec(std::size_t(n), -1.0), Vec(std::size_t(n), 1.1), {1}, {0.5}};
    NnVerifyOptions o = cora_vnncomp_options("overflow");
    o.falsification_order = "bound-first";
    o.bab_falsification_method = "center";
    o.max_verif_iter = 2;
    const double start = now_seconds();
    net.verify(aux_property(c), kDecided, o);
    const double full = now_seconds() - start;
    for (int i = 1; i <= 40; ++i) {
        const NnVerifyResult r = net.verify(aux_property(c), full * double(i) / 40.0, o);
        check(r.status != "unsat", "a run out of time verifies nothing");
    }
}

/// The affine forms of the crossing neurons: not applicable where a center overflows.
void affine_table() {
    for (const double big : {1.0, 1e308}) {
        // the ReLU's input x_1 + big (x_2 + x_3 + x_4), the last three inputs fixed
        const Case c{
            "affine",
            {{{1, big, big, big}, 1, 4, Activation::relu}, {{1}, 1, 1, Activation::identity}},
            {},
            {},
            {},
            {}};
        const ZonoNet net(aux_network(c), 4, 1, "bounds", "length");
        const Tensor x = Tensor({{-3.0, 1.0, 1.0, 1.0}}), r = Tensor({{1.0, 0.0, 0.0, 0.0}});
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, true);
        const AffineTable t = priv_affine_table(out, net, ZonoBounds{}, x, r, {}, 1 << 30);
        check(t.applicable == (big == 1.0), "affine forms: applicable within the float range only");
    }
}

/// The same networks within the float range, the unsafe set out of reach: verified.
void finite_cases() {
    for (Case c : aux_cases()) {
        for (Map &m : c.maps) {
            for (double &w : m.W) {
                w = w > 0 ? 1 : (w < 0 ? -1 : 0);
            }
        }
        c.big = 1;
        c.b.assign(c.b.size(), -100);
        for (const auto &[name, o] : aux_strategies()) {
            // the bounding "zonotope" takes a chain only
            if (name == "zonotope" && !aux_network(c).is_chain()) {
                continue;
            }
            const NnVerifyResult r = aux_network(c).verify(aux_property(c), kDecided, o);
            check(r.status == "unsat", c.name + ", " + name + ": out of reach, so unsat");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        overflowing_cases();
        nonfinite_children();
        infinite_rows();
        out_of_range();
        out_of_time();
        affine_table();
        finite_cases();
    });
    return test::finish("neuralNetwork verify beyond the float range");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

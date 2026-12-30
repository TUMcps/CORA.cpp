// test_neural_network_verify_outward - verify with outward rounding, from the option to the verdict
//
// The option "on" rounds every bound outward and "auto" does so on the lean backend alone. A
// network or an option with a step without a formula is refused by "on"; "auto" leaves the rounding
// off and the result's fallbacks have the reason.
//
// No margin is needed then: at a margin of 0 no strategy verifies an unsafe set that a known input
// reaches, neither of the stored networks of large values (verify_rounding_cases.h) nor of random
// networks on tiny intervals, whose unsafe set starts at the exact output of an end of the interval
// (exact arithmetic). Unsafe sets that are farther away are verified.

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA rounds to nearest and does not count the error
// PROPERTY: coracpp/neuralNetwork/outward_rounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "exact_points.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "testing.h"
#include "verify_rounding_cases.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;
using test::Exact;
using test::exact_linear;
using test::Point;
using test::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The network of the layers with one activation between them.
NeuralNetwork aux_network(const std::vector<Layer> &layers, Activation between) {
    std::vector<Activation> acts(layers.size(), between);
    acts.back() = Activation::identity;
    return {cora::nn::detail::Pairs{}, layers, acts};
}

/// The unsafe set A y <= b (K, m), (K) on the interval [lo, hi].
NnProperty aux_property(const Tensor &lo, const Tensor &hi, const Tensor &A, const Tensor &b) {
    NnProperty p;
    p.lo = lo;
    p.hi = hi;
    p.A = A.expand_dims(0);
    p.b = b.expand_dims(0);
    p.poly_case = {0};
    return p;
}

/// The strategies that decide in different places, with outward rounding and no margin.
std::vector<std::pair<std::string, NnVerifyOptions>> aux_strategies() {
    std::vector<std::pair<std::string, NnVerifyOptions>> s;
    for (const std::string preset : {"lsnc_relu", "acasxu", "cora_2024", "cifar100_2024",
                                     "tllverifybench_2023", "relusplitter_2026"}) {
        s.emplace_back(preset, vnncomp_options(preset));
    }
    // the boundings and refinements alone
    for (const std::string bounding : {"zonotope", "conzonotope", "zonotope-alpha"}) {
        NnVerifyOptions o;
        o.bounding_method = bounding;
        s.emplace_back(bounding, o);
    }
    for (const std::string method : {"naive", "crown-bab", "relu-bab"}) {
        NnVerifyOptions o = vnncomp_options("rounding");
        o.refinement_method = method;
        s.emplace_back(method, o);
    }
    // the bounds alone: no attack before them, no margin
    for (auto &[name, o] : s) {
        o.outward_rounding = "on";
        o.verified_margin = 0;
        o.max_verif_iter = 20;
        o.falsification_order = "bound-first";
        o.dual_certificate = false;
        o.crown_product_steps = 0;
    }
    return s;
}


// The option --------------------------------------------------------------------------------------

/// Whether the run rounded outward, and the reason that its fallbacks have if not.
std::pair<bool, std::string> aux_rounded(const NnVerifyResult &r) {
    std::string why;
    for (const NnFallback &f : r.fallbacks) {
        why = f.replaced == "outward rounding" ? f.why : why;
    }
    return {r.stats.at("outward_rounding") == 1, why};
}

/// "auto", "on" and "off" on networks with and without a formula for every step.
void the_option(const std::string &backend) {
    const std::vector<Layer> layers{{Tensor({{1.0, 2.0}, {-1.0, 1.0}}), Tensor({0.5, 0.0})},
                                    {Tensor({{1.0, 1.0}}), Tensor({0.0})}};
    const NnProperty p =
        aux_property(Tensor({{-1.0, -1.0}}), Tensor({{1.0, 1.0}}), Tensor({{1.0}}), Tensor({-9.0}));
    const auto run = [&](const std::string &rounding, Activation act, bool dual) {
        NnVerifyOptions o;
        o.outward_rounding = rounding;
        o.dual_certificate = dual;
        return aux_rounded(aux_network(layers, act).verify(p, 1.0, o));
    };
    const std::pair<bool, std::string> plain{false, ""};
    // a ReLU network has formulas throughout
    const bool lean = backend == "lean";
    check(run("auto", Activation::relu, false) == std::pair{lean, std::string()},
          backend + ": auto rounds outward on lean alone");
    check(run("on", Activation::relu, false).first, backend + ": on");
    check(run("off", Activation::relu, false) == plain, backend + ": off");
    // a sigmoid or the check's dual bound has none: "on" is refused, "auto" says why it is off
    for (const auto &[act, dual] :
         {std::pair{Activation::sigmoid, false}, {Activation::relu, true}}) {
        const auto [on, why] = run("auto", act, dual);
        const std::string name = dual ? "dual_certificate" : "activation";
        check(!on && (why.find(name) != std::string::npos) == lean,
              backend + ", " + name + ": auto stays off, on lean with the reason");
        check(test::raises([&, a = act, d = dual] { run("on", a, d); }, Error::not_supported),
              backend + ", " + name + ": on is refused");
    }
}


// The verdicts ------------------------------------------------------------------------------------

/// The stored networks of large values: their unsafe sets are reached, so none is verified.
void stored_cases() {
    const std::vector<test::RoundingCase> cases = test::verify_rounding_cases();
    for (const auto &[name, o] : aux_strategies()) {
        // the first cases by every strategy, each other one by the strategy that failed
        for (std::size_t i = 0; i < cases.size(); ++i) {
            if (i >= 3 && cases[i].strategy != name) {
                continue;
            }
            const test::RoundingCase &c = cases[i];
            std::vector<Layer> layers;
            layers.reserve(c.layers.size());
            for (const auto &[W, b] : c.layers) {
                layers.push_back({W, b});
            }
            const NnVerifyResult r = aux_network(layers, Activation::relu)
                                         .verify(aux_property(c.lo, c.hi, c.A, c.b), 0.05, o);
            check(r.status != "unsat", c.name + ", " + name + ": reached, so not unsat");
        }
    }
}

/// The least double that is at least the number.
double aux_above(const Exact &v) {
    double x = v.sign();
    Exact gap = v;
    gap.add(-x);
    return gap.sign() > 0 ? std::nextafter(x, std::numeric_limits<double>::infinity()) : x;
}

/// Random networks of one input on tiny intervals: the unsafe set y <= t with t at the exact output
/// of an end is reached; that below the outputs by a part of their size is verified.
void random_networks() {
    std::map<std::string, int> verified;
    const auto strategies = aux_strategies();
    int trials = 0;
    for (const bool wide : {false, true}) {
        Rng rng(4);
        Random rnd{rng, wide};
        for (int trial = 0; trial < 36; ++trial) {
            // the network, an interval of a few units in the last place up to 2^-20 of its center
            std::vector<Layer> layers;
            for (const auto &[in, out] : {std::pair{1, 6}, {6, 5}, {5, 1}}) {
                layers.push_back({rnd.matrix(out, in), rnd.matrix(out, 1).reshape({out})});
            }
            const double x = rnd.number();
            const double r = std::abs(x) * std::ldexp(1.0, -int(rnd.rng.uniform(20.0, 52.0)));
            const NeuralNetwork nn = aux_network(layers, Activation::relu);
            // the exact outputs at both ends, and the size of what cancels in them
            double least = std::numeric_limits<double>::infinity();
            for (const double at : {x - r, x + r}) {
                Point z(1);
                z[0].add(at);
                for (std::size_t k = 0; k < layers.size(); ++k) {
                    z = exact_linear(layers[k].W, layers[k].b, z);
                    for (Exact &v : z) {
                        v = k + 1 < layers.size() && v.sign() < 0 ? Exact{} : v;
                    }
                }
                least = std::min(least, aux_above(z[0]));
            }
            const Tensor lo = Tensor({{x - r}}), hi = Tensor({{x + r}});
            const double size = nn.evaluate(lo).abs().item() + (hi - lo).item() * 0x1p20 +
                                std::abs(least) + 0x1p-20;
            const auto &[name, o] = strategies[std::size_t(trial) % strategies.size()];
            const NnVerifyResult reached =
                nn.verify(aux_property(lo, hi, Tensor({{1.0}}), Tensor({least})), 0.1, o);
            check(reached.status != "unsat", name + ": the end is unsafe, so not unsat");
            // far below: verified
            ++trials;
            const Tensor far = Tensor({least - (wide ? 0x1p30 : 1.0) * size});
            verified[name] +=
                nn.verify(aux_property(lo, hi, Tensor({{1.0}}), far), 0.1, o).status == "unsat";
        }
    }
    int total = 0;
    for (const auto &[name, n] : verified) {
        check(n > 0, name + ": verifies unsafe sets that are far away");
        total += n;
    }
    check(total > trials * 9 / 10, "most of the unsafe sets that are far away are verified");
}

/// CROWN's bounds of the neurons of layer 2 on the windows that they read, over x +- r: with the
/// same record and bounds before them, those that round outward are strictly wider.
void aux_wider_windows(const NeuralNetwork &nn, const Tensor &x, const Tensor &r) {
    const double inf = std::numeric_limits<double>::infinity();
    ZonoNet net(nn, inf, inf, "singh", "length");
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    std::vector<ZonoBounds> bounds;
    std::map<std::string, double> stats;
    for (const bool outward : {false, true}) {
        net.outward = outward;
        bounds.push_back(priv_crown_bounds(out, net, x, r, 0, 0.1, 1 << 28, inf, false, &stats,
                                           false, 0.0, inf, true));
    }
    // the neurons whose bound came from a window, not from the record
    const Tensor &l0 = bounds[0].l[1], &l1 = bounds[1].l[1];
    const Tensor windowed = l0.greater(out.layers[1].l);
    check(stats.count("fallback_windows") == 0 && windowed.sum().item() > 0,
          "windows: some bounds are theirs");
    check(windowed.multiply(l1.greater_equal(l0)).sum().item() == 0,
          "windows: every bound is wider with outward rounding");
}

/// CROWN's bounds of a convolution's neurons on the windows that they read round outward too.
void windows() {
    Rng rng(4);
    Random rnd{rng, false};
    Conv2dOptions same;
    same.pads = {1, 1, 1, 1};
    for (int trial = 0; trial < 3; ++trial) {
        // three convolutions of 3 x 3 on 6 x 6 pixels, then a row
        std::vector<Layer> layers;
        for (const auto &[in, out] : {std::pair{1, 2}, {2, 2}, {2, 2}}) {
            layers.emplace_back(Conv2d(rnd.matrix(out, in * 9).reshape({out, in, 3, 3}),
                                       rnd.matrix(1, out * 36).reshape({out * 36}), {in, 6, 6},
                                       same));
        }
        layers.push_back({rnd.matrix(1, 72), Tensor({0.0})});
        const NeuralNetwork nn = aux_network(layers, Activation::relu);
        const Tensor x = rnd.matrix(1, 36), y = nn.evaluate(x);
        aux_wider_windows(nn, x, x.zeros_like() + 0.3);
        // relu-bab with the windows, near and far from the output at the center
        NnVerifyOptions o = vnncomp_options("rounding");
        o.refinement_method = "relu-bab";
        o.relu_bab_crown_windows = true;
        o.relu_bab_crown_rounds = std::max<int64_t>(1, o.relu_bab_crown_rounds);
        o.outward_rounding = "on";
        const auto verdict = [&](double t) {
            return nn.verify(aux_property(x - 1e-3, x + 1e-3, Tensor({{1.0}}), Tensor({t})), 10.0,
                             o);
        };
        check(verdict(y.item()).status != "unsat", "windows: the center is unsafe");
        const NnVerifyResult far = verdict(y.item() - 1.0);
        check(far.status == "unsat", "windows: an unsafe set far away is verified");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &backend) {
        the_option(backend);
        stored_cases();
        random_networks();
        windows();
    });
    return test::finish("neuralNetwork verify with outward rounding");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

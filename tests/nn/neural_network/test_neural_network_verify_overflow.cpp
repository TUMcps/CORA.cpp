// test_neural_network_verify_overflow - verify on networks whose bounds leave the float range
//
// Small networks with finite float64 weights whose zonotopes overflow, each with an unsafe set that
// a known input reaches: no strategy may answer "unsat", whatever becomes of an infinite bound or
// one that is not a number. The conzonotope refinement counts such children (nonfinite_children)
// instead of taking them as empty, and it ends. The same networks with small weights, and an
// unsafe set out of reach, are still verified.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify takes a child that is not a number as empty

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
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
};

NeuralNetwork aux_network(const Case &c) {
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
        c.b.assign(c.b.size(), -100);
        for (const auto &[name, o] : aux_strategies()) {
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
        affine_table();
        finite_cases();
    });
    return test::finish("neuralNetwork verify beyond the float range");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

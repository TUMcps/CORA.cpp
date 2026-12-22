// test_neural_network_verify_overflow - verify on networks whose bounds leave the float range
//
// Small networks with finite float64 weights whose zonotopes overflow, each with an unsafe set that
// a known input reaches: no strategy may answer "unsat", whatever becomes of an infinite bound or
// one that is not a number. The conzonotope refinement counts such children (nonfinite_children)
// instead of taking them as empty, and it ends. The same networks with small weights, and an
// unsafe set out of reach, are still verified.

// Authors:       ---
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

constexpr double kTimeout = 2; // seconds per verify: an open verdict ends by its iterations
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
    };
}

/// No strategy verifies an unsafe set that is reached, and the search ends.
void overflowing_cases() {
    for (const Case &c : aux_cases()) {
        const NeuralNetwork net = aux_network(c);
        for (const auto &[name, o] : aux_strategies()) {
            const NnVerifyResult r = net.verify(aux_property(c), kTimeout, o);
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
        const NnVerifyResult r = aux_network(c).verify(aux_property(c), kTimeout, o);
        const auto count = [&](const std::string &key) {
            const auto at = r.stats.find(key);
            return at == r.stats.end() ? 0.0 : at->second;
        };
        check(count("nonfinite_children") > 0, order + ": the children are counted");
        check(count("empty_children") == 0, order + ": none of them is empty");
        check(count("iterations") < double(kIterations), order + ": none is refined again");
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
        c.b = {-100, 200};
        for (const auto &[name, o] : aux_strategies()) {
            const NnVerifyResult r = aux_network(c).verify(aux_property(c), kTimeout, o);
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
        finite_cases();
    });
    return test::finish("neuralNetwork verify beyond the float range");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

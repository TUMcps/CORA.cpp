// test_lean_nn_verify_open - verify proves no set that holds a counterexample of CORALean's check
//
// Properties with a point that neuralNetwork.isCounterexample accepts: the point lies in the box
// and its exact output in the unsafe set. So "unsat" would be wrong, whatever becomes of the
// bounds: generators, centers and rows beyond the float range, children that are not a number, an
// exp without a line, and a run that ends within a batch. A strategy of the caller proves nothing
// where it refuses the network, and its point counts only if the check accepts it. The oracle's
// numbers have no largest one, so only the verdict can be compared here, not the bounds.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify takes a child that is not a number as empty
// ORACLE: coracpp/neuralNetwork/verify_loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn_graph_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// One affine map without a bias, and its activation.
struct Map {
    Vec W;
    int64_t rows, cols;
    Activation act;
};

/// A network, a box, the unsafe set A y <= b and a point of the box that reaches it.
struct Case {
    std::string name;
    std::vector<Map> maps;
    Vec lo, hi, A, b, x;
};

/// The network of a case.
NeuralNetwork aux_network(const Case &c) {
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    for (const Map &m : c.maps) {
        layers.push_back({Tensor::from_data(m.W, {m.rows, m.cols}), Tensor::zeros({m.rows})});
        acts.push_back(m.act);
    }
    return {cora::nn::detail::Pairs{}, layers, acts};
}

/// The property of a case, whose point the oracle's check accepts.
NnProperty aux_property(const Case &c, const NeuralNetwork &nn) {
    const auto n = int64_t(c.lo.size()), K = int64_t(c.b.size());
    NnProperty p;
    p.lo = Tensor::from_data(c.lo, {1, n});
    p.hi = Tensor::from_data(c.hi, {1, n});
    p.A = Tensor::from_data(c.A, {1, K, int64_t(c.A.size()) / K});
    p.b = Tensor::from_data(c.b, {1, K});
    p.poly_case = {0};
    const std::vector<lean::NnGraphLayer> graph =
        aux_graph(nn, std::vector<bool>(c.maps.size(), false));
    test::check(lean::is_counterexample(graph, Tensor::from_data(c.x, {n}), p.lo, p.hi,
                                        p.A.squeeze(0), p.b.reshape({K, 1}), K, {0}),
                c.name + ": the point is a counterexample");
    return p;
}

/// The bounding "conzonotope", the search first: a wrong proof is not hidden by a counterexample.
NnVerifyOptions aux_options(const std::string &order) {
    NnVerifyOptions o = cora_vnncomp_options("open");
    o.fourier_motzkin_order = order;
    o.falsification_order = "bound-first";
    o.bab_falsification_method = "center";
    o.max_verif_iter = 20;
    return o;
}

/// The networks whose bounds overflow.
std::vector<Case> aux_cases() {
    const Activation id = Activation::identity, relu = Activation::relu;
    const Vec row = {-1, 1}, between = {-1e307, 1.5e307};
    return {
        // the generator 4e308 overflows, alone, before a ReLU and only behind one
        {"generator", {{{1e308}, 1, 1, id}}, {-4}, {4}, row, between, {0.12}},
        {"before a ReLU",
         {{{1e308, -1e308}, 2, 1, relu}, {{1, 0}, 1, 2, id}},
         {-4},
         {4},
         row,
         between,
         {0.12}},
        {"behind a ReLU",
         {{{1e200, -1e200}, 2, 1, relu}, {{1e108, -1e108}, 1, 2, id}},
         {-4},
         {4},
         row,
         between,
         {0.12}},
        // the center 2e308 overflows, the generators do not; also before a ReLU
        {"center",
         {{{0, 1e308, 1e308, 1, 0, 0}, 2, 3, id}, {{0.1, 1}, 1, 2, id}},
         {0, 0.75, 0.75},
         {1, 1.25, 1.25},
         {1},
         {5e307},
         {0.5, 0.75, 0.75}},
        {"center before a ReLU",
         {{{0, 1e308, 1e308, 1, 0, 0}, 2, 3, relu}, {{0.1, 1}, 1, 2, id}},
         {0, 0.75, 0.75},
         {1, 1.25, 1.25},
         {1},
         {5e307},
         {0.5, 0.75, 0.75}},
        // x in [1, 1.7], away from 0: a row taken at d / inf = 0 cuts it off
        {"infinite row", {{{1e308}, 1, 1, id}}, {-4}, {4}, row, {-1e308, 1.7e308}, {1.5}},
        // exp(1000) has no line
        {"exp",
         {{{1}, 1, 1, Activation::exp}, {{1}, 1, 1, id}},
         {-1000},
         {1001},
         {1, -1},
         {2, -0.5},
         {0.25}},
    };
}

/// No case is verified, with children of two and of eight pieces.
void aux_check_cases() {
    for (const Case &c : aux_cases()) {
        const NeuralNetwork nn = aux_network(c);
        const NnProperty p = aux_property(c, nn);
        for (const std::string order : {"cora", "coralean"}) {
            for (const int64_t pieces : {2, 8}) {
                NnVerifyOptions o = aux_options(order);
                o.num_splits = pieces;
                o.num_dimensions = 1;
                const NnVerifyResult r = nn.verify(p, 0.5, o);
                test::check(r.status != "unsat",
                            c.name + ", " + order + ", " + std::to_string(pieces) + " pieces");
                // nor is a bound of the whole set above zero, or no number
                const auto root = r.stats.find("check_root_margin");
                test::check(root == r.stats.end() || root->second <= 0,
                            c.name + ", " + order + ": no bound of the root above zero");
                // a child that is not a number is counted, and it does not come back
                const auto children = r.stats.find("nonfinite_children");
                test::check(c.name != "generator" ||
                                (children != r.stats.end() && children->second > 0 &&
                                 r.stats.at("iterations") < double(o.max_verif_iter)),
                            c.name + ": its children stay open and leave the queue");
            }
        }
    }
}

/// A run that ends within a batch verifies nothing: a heuristic of the caller lets the time pass.
void aux_check_time() {
    // y = x, the unsafe set y <= 0.25 on [0, 1]: open at the root
    const Case c{"time", {{{1}, 1, 1, Activation::identity}}, {0}, {1}, {1}, {0.25}, {0.125}};
    const NeuralNetwork nn = aux_network(c);
    const double limit = 2.0;
    for (const std::string order : {"cora", "coralean"}) {
        const double start = now_seconds();
        int calls = 0;
        double called = 0.0;
        register_heuristic("late", {[&](const HeuristicInputs &in) {
                               ++calls;
                               called = now_seconds() - start;
                               while (now_seconds() - start < limit + 0.1) {
                                   std::this_thread::sleep_for(std::chrono::milliseconds(10));
                               }
                               return in.u - in.l;
                           }});
        NnVerifyOptions o = aux_options(order);
        o.input_split_heuristic = "late";
        o.num_dimensions = 1;
        const NnVerifyResult r = nn.verify(aux_property(c, nn), limit, o);
        test::check(calls == 1 && called < limit && r.stats.at("iterations") == 0.0,
                    "the time ends within the first batch");
        test::check(r.status != "unsat", "a run out of time verifies nothing");
    }
}

/// A bounding of the caller: whether it takes the network, its answer and its point.
struct Fixed : Bounding {
    Fixed(bool takes_it, std::string says, Vec at)
        : takes(takes_it), answer(std::move(says)), point(std::move(at)) {}
    bool prepare(NnProblem &) override { return takes; }
    std::string branch_and_bound(NnProblem &, double, std::map<std::string, double> &,
                                 AttackResult &found) override {
        found.x = point;
        found.y = {-1e9};
        return answer;
    }
    bool takes;
    std::string answer;
    Vec point;
};

/// An attack of the caller that answers a point.
struct FixedAttack : Attack {
    explicit FixedAttack(Vec at) : point(std::move(at)) {}
    AttackResult run(NnProblem &, double, int64_t) override {
        AttackResult r;
        r.x = point;
        r.y = {-1e9};
        return r;
    }
    Vec point;
};

/// Strategies of the caller: no proof from a bounding that does not take the network, in one or in
/// many cases, and no counterexample that the oracle's check refuses.
void aux_check_callers() {
    // y = x, the unsafe set y <= 0.25 on 400 boxes [0, 1]
    const Case c{"callers", {{{1}, 1, 1, Activation::identity}}, {0}, {1}, {1}, {0.25}, {0.125}};
    const NeuralNetwork nn = aux_network(c);
    const NnProperty one = aux_property(c, nn);
    const int64_t C = 400;
    NnProperty many;
    many.lo = one.lo.broadcast_to({C, 1});
    many.hi = one.hi.broadcast_to({C, 1});
    many.A = one.A.broadcast_to({C, 1, 1});
    many.b = one.b.broadcast_to({C, 1});
    for (int64_t k = 0; k < C; ++k) {
        many.poly_case.push_back(k);
    }
    NnVerifyOptions o;
    o.bounding_method = o.falsification_method = "fixed";
    o.falsification_order = "bound-first";
    const auto run = [&](const NnProperty &p, bool takes, const std::string &answer, const Vec &x) {
        register_bounding("fixed", [=](const NnVerifyOptions &) {
            return std::make_unique<Fixed>(takes, answer, x);
        });
        register_attack("fixed",
                        [=](const NnVerifyOptions &) { return std::make_unique<FixedAttack>(x); });
        return nn.verify(p, 1.0, o).status;
    };
    // a point that is no counterexample
    const Vec safe{0.75};
    test::check(!lean::is_counterexample(aux_graph(nn, {false}), Tensor::from_data(safe, {1}),
                                         one.lo, one.hi, one.A.squeeze(0), one.b, 1, {0}),
                "the other point is no counterexample");
    test::check(run(one, false, "unsat", safe) == "unknown" &&
                    run(many, false, "unsat", safe) == "unknown",
                "a bounding that does not take the network proves nothing");
    // the first of the chunks taken, the others not
    int made = 0;
    register_bounding("fixed", [&](const NnVerifyOptions &) {
        return std::make_unique<Fixed>(++made <= 2, "unsat", safe);
    });
    test::check(nn.verify(many, 60.0, o).status == "unknown" && made > 2,
                "a chunk that the bounding does not take is not verified");
    test::check(run(one, true, "sat", safe) == "unknown", "the bounding's point is checked");
    test::check(run(one, true, "unknown", safe) == "unknown", "the attack's point is checked");
    test::check(run(one, true, "sat", c.x) == "sat", "a counterexample is taken");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.isCounterexample")) {
        return 0;
    }
    oracle::run("neuralNetwork.isCounterexample", [](oracle::Random &) {
        if (oracle::pass() == "lean") {
            aux_check_cases();
            aux_check_time();
            aux_check_callers();
        }
    });
    return test::finish("verify on sets with a counterexample of the oracle's");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

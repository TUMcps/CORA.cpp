// test_lean_nn_verify_budgets - what verify does where memory ends, told by its counts
//
// The parts of a run that no bound shows, as every bound holds either way: how many rows a pass
// takes (memory ends in the second pass, so the second row is without a bound), which net is left
// where the root does not fit, which budgets were cut, and what the statistics say of the products'
// planes. These checks have no oracle number. Against CORALean, bit for bit on lean: the root's
// steps where a margin is met exactly, and the search where the look-ahead runs out of memory,
// whose splits are those of the score.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/crown_bab
// ORACLE: coracpp/neuralNetwork/verify_bounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Of a result's statistics the count of the name, 0 if it is not there.
double aux_stat(const NnVerifyResult &r, const std::string &name) {
    const auto at = r.stats.find(name);
    return at == r.stats.end() ? 0.0 : at->second;
}

/// crown-bab in the oracle's scope with few steps.
NnVerifyOptions aux_crown_options() {
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.refinement_method = "crown-bab";
    o.falsification_method = "center";
    o.relu_bab_crown_iterations = 2;
    o.crown_bab_steps = 3;
    o.crown_bab_root_steps = 3;
    o.crown_bab_batch = 4;
    return o;
}

/// A small network and one interval with `count` polytopes of one row each, open at any margin.
struct Problem {
    NeuralNetwork nn;
    NnProperty p;
};
Problem aux_problem(oracle::Random &rnd, int64_t count) {
    Problem out{aux_net(rnd, {2, 4, 4, 3}, 0.8), aux_property(rnd, 2, 3, count, 0.5, 1, 0.0)};
    out.p.lo = out.p.lo.slice(0, 0, 1);
    out.p.hi = out.p.hi.slice(0, 0, 1);
    out.p.poly_case.assign(std::size_t(count), 0);
    out.p.b = out.p.b.full_like(out.p.b.shape(), aux_least_row(rnd, out.nn, out.p) - 0.3);
    return out;
}

/// The budgets that were cut are in the statistics, and no other: sets of 4 generators and twice 12
/// slots, at 16 factors (6 slots per layer) and at 2 (no slot, 2 generators).
void aux_check_cut(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {4, 12, 12, 3}, 0.5);
    const NnProperty p = aux_property(rnd, 4, 3, 1, 0.5, 1, 0.0);
    // the numbers of a set per factor: the input's, the layers' outputs, the largest map's work
    // and the property's row
    int64_t elements = 4 + 1, work = 0;
    for (const Layer &layer : nn.pairs().layers) {
        elements += layer.outputs();
        work = std::max(work, layer.work());
    }
    elements += work;
    NnVerifyOptions o = aux_options();
    o.max_verif_iter = 1;
    o.batch_memory_budget = int64_t(1) << 30;
    const auto cut = [&](int64_t factors, bool slots, bool gens) {
        o.memory_budget = 8 * 4 * factors * elements;
        const NnVerifyResult r = nn.verify(p, 1e6, o);
        const std::string at = std::to_string(factors) + " factors: ";
        test::check((r.stats.count("slot_budget") > 0) == slots, at + "the slots cut or not");
        test::check((r.stats.count("init_gen_budget") > 0) == gens,
                    at + "the generators cut or not");
        return r;
    };
    cut(28, false, false);
    test::check(aux_stat(cut(16, true, false), "slot_budget") == 6, "6 slots per layer are left");
    const NnVerifyResult few = cut(2, true, true);
    test::check(aux_stat(few, "slot_budget") == 0 && aux_stat(few, "init_gen_budget") == 2,
                "no slot and 2 generators are left");
}

/// A budget of a byte bounds the rows of three polytopes one by one: where memory ends in the
/// second pass, the second row alone has no bound, and no form has its slopes.
void aux_check_rows(oracle::Random &rnd) {
    const Problem c = aux_problem(rnd, 3);
    NnVerifyOptions o = aux_crown_options();
    o.verified_margin = 1e3;
    o.crown_bab_memory_budget = 1;
    o.affine_bab = true;
    std::vector<NnVerifyGuide> guides;
    priv_trace_guides(&guides);
    priv_inject_oom("crown_bab_bound", 1, 1);
    const NnVerifyResult roots = c.nn.verify(c.p, 1e6, o);
    priv_trace_guides(nullptr);
    const std::vector<double> root = guides.empty() ? std::vector<double>{} : guides[0].root;
    test::check(root.size() == 3 && std::isfinite(root[0]) && std::isinf(root[1]) &&
                    std::isfinite(root[2]),
                "memory ends in the second pass of the roots: the second row has no bound");
    test::check(roots.status == "unknown", "a margin out of reach stays open");
    // three passes of the roots, then the second of the slopes
    priv_inject_oom("crown_bab_bound", 4, 1);
    const NnVerifyResult slopes = c.nn.verify(c.p, 1e6, o);
    priv_inject_oom("crown_bab_bound", 0, 0);
    test::check(aux_stat(slopes, "affine_bab_oom") == 1,
                "memory ends in the second pass of the slopes");
}

/// A root that fits at no size, on a batch of 2 generators without slots: the batch's net stays, so
/// that out of memory nothing is left to shrink but the bounds of the layers.
void aux_check_batch_net(oracle::Random &rnd) {
    const Problem c = aux_problem(rnd, 1);
    NnVerifyOptions o = aux_crown_options();
    o.num_init_gens = 2;
    o.num_approx_err = 0;
    o.relu_bab_memory_budget = 1;
    priv_inject_oom("crown_bab_root", 0, 1);
    const NnVerifyResult r = c.nn.verify(c.p, 1e6, o);
    priv_inject_oom("crown_bab_root", 0, 0);
    test::check(aux_stat(r, "fallback_layer_bounds") == 1 && aux_stat(r, "fallback_root_oom") == 0,
                "a root of the batch's size is the batch's net");
}

/// The root's first bound is the margin itself: it does not verify, and the steps go on.
void aux_check_margin(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    int more = 0;
    for (int trial = 0; trial < 6; ++trial) {
        Problem c = aux_problem(rnd, 1);
        c.p.b = c.p.b - 2.0; // the margins of the rows are above 0
        NnVerifyOptions o = aux_crown_options();
        o.verified_margin = 1e3;
        o.crown_bab_root_steps = 0;
        const double start = aux_stat(c.nn.verify(c.p, 1e6, o), "crown_bab_root_margin");
        o.verified_margin = start;
        o.crown_bab_root_steps = 3;
        const NnVerifyResult r = aux_check_crown_run("the margin of the start", c.nn, c.p, o, seen);
        more += aux_stat(r, "crown_bab_root_margin") > start ? 1 : 0;
    }
    test::check(more > 0, "steps beyond a bound that is the margin");
}

/// The products' planes in the statistics: left out only on a network with products, where steps on
/// them are asked for and no time is left.
void aux_check_products(oracle::Random &rnd) {
    const Problem relu = aux_problem(rnd, 1);
    const std::vector<Layer> layers = {{rnd.matrix(4, 2) * 0.6, rnd.point(4) * 0.3},
                                       {rnd.matrix(3, 4) * 0.6, rnd.point(3) * 0.1}};
    const NeuralNetwork product(cora::nn::detail::Pairs{}, layers,
                                {Activation::product, Activation::identity});
    const auto left_out = [&](const NeuralNetwork &nn, int64_t steps, double share) {
        NnVerifyOptions o = aux_crown_options();
        o.verified_margin = 1e3;
        o.crown_product_steps = steps;
        o.crown_product_max_share = share;
        const NnVerifyResult r = nn.verify(relu.p, 1e6, o);
        test::check(r.stats.count("crown_product_planes") == 1, "CROWN's rounds ran");
        return aux_stat(r, "fallback_product_planes");
    };
    test::check(left_out(product, 2, 0.0) == 1, "a product, steps and no time: left out");
    test::check(left_out(product, 0, 0.0) == 0, "a product without steps: nothing left out");
    test::check(left_out(product, 2, 1.0) == 0, "a product, steps and time: not left out");
    test::check(left_out(relu.nn, 2, 0.0) == 0, "no product: nothing left out");
}

/// The look-ahead out of memory: the splits are those of the score, the oracle's.
void aux_check_look_ahead(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    double nodes = 0;
    for (int trial = 0; trial < 4; ++trial) {
        const Problem c = aux_problem(rnd, 1);
        NnVerifyOptions o = aux_crown_options();
        o.crown_bab_fsb = 3;
        priv_inject_oom("crown_bab_look_ahead", 0, int64_t(1) << 40);
        const NnVerifyResult r = aux_check_crown_run("no memory to look ahead", c.nn, c.p, o, seen);
        priv_inject_oom("crown_bab_look_ahead", 0, 0);
        nodes += aux_stat(r, "crown_bab_nodes");
        test::check(aux_stat(r, "crown_bab_nodes") == 0 || aux_stat(r, "fallback_look_ahead") > 0,
                    "a look-ahead without memory is in the statistics");
    }
    test::check(nodes > 0, "the runs split neurons");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyCrownBab", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        test::run_case("the budgets cut", [&] { aux_check_cut(rnd); });
        test::run_case("rows of a pass", [&] { aux_check_rows(rnd); });
        test::run_case("the batch's net", [&] { aux_check_batch_net(rnd); });
        test::run_case("the margin", [&] { aux_check_margin(rnd); });
        test::run_case("products", [&] { aux_check_products(rnd); });
        test::run_case("the look-ahead", [&] { aux_check_look_ahead(rnd); });
    });
    return test::finish("what verify does where memory ends");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_lean_nn_verify_budgets - what verify does where memory ends, told by its counts
//
// The parts of a run that no bound shows, as every bound holds either way: how many rows a pass
// takes (memory ends in the second pass, so the second row is without a bound), which budgets were
// cut, and what the statistics say of the products'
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
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <new>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the memory that new gives holds the integer 1 in every eight bytes; as a double that is
/// the least number above 0.
bool &aux_fresh_ones() {
    static bool ones = false;
    return ones;
}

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
    o.input_split_heuristic = o.input_generator_heuristic = "zono-norm-gradient";
    o.approx_error_order = "length";
    o.max_verif_iter = 1;
    o.batch_memory_budget = int64_t(1) << 30;
    const auto cut = [&](int64_t factors, bool slots, bool gens) {
        // the oracle's run at the slots and generators that are left
        NnVerifyOptions theirs = o;
        theirs.num_approx_err = gens ? 0 : slots ? 6 : o.num_approx_err;
        theirs.num_init_gens = gens ? 2 : o.num_init_gens;
        o.memory_budget = 8 * 4 * factors * elements;
        aux_check_run(std::to_string(factors) + " factors", nn, p, o, &theirs);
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

/// A budget of one row's pass (32 numbers per entry of the layers) bounds the rows of three
/// polytopes one by one: where memory ends in the second pass, the second row alone has no bound,
/// and no form has its slopes.
void aux_check_rows(oracle::Random &rnd) {
    const Problem c = aux_problem(rnd, 3);
    NnVerifyOptions o = aux_crown_options();
    o.verified_margin = 1e3;
    int64_t entries = 2;
    for (const Layer &layer : c.nn.pairs().layers) {
        entries += layer.outputs() + layer.work();
    }
    o.crown_bab_memory_budget = 8 * 32 * entries;
    o.affine_bab = true;
    // the roots by the oracle's own steps, for the rows that have a bound
    const std::vector<double> theirs =
        lean::verify_crown_bab(c.nn, c.p, o, nullptr, int64_t(1) << 30).searches.at(0).root;
    const auto same = [&](const std::string &what, const std::vector<double> &root) {
        test::check(root.size() == theirs.size(), what + ": the oracle's rows");
        for (std::size_t k = 0; k < std::min(root.size(), theirs.size()); ++k) {
            if (std::isfinite(root[k])) {
                oracle::check(what + ": the root of a row", root[k] + 0.0, theirs[k] + 0.0);
            }
        }
    };
    std::vector<NnVerifyGuide> guides;
    priv_trace_guides(&guides);
    priv_inject_oom("crown_bab_bound", 1, 1);
    const NnVerifyResult roots = c.nn.verify(c.p, 1e6, o);
    priv_trace_guides(nullptr);
    const std::vector<double> root = guides.empty() ? std::vector<double>{} : guides[0].root;
    test::check(root.size() == 3 && std::isfinite(root[0]) && std::isinf(root[1]) &&
                    std::isfinite(root[2]),
                "memory ends in the second pass of the roots: the second row has no bound");
    same("memory ends at the roots", root);
    test::check(roots.status == "unknown", "a margin out of reach stays open");
    // three passes of the roots, then the second of the slopes
    priv_inject_oom("crown_bab_bound", 4, 1);
    guides.clear();
    priv_trace_guides(&guides);
    const NnVerifyResult slopes = c.nn.verify(c.p, 1e6, o);
    priv_trace_guides(nullptr);
    priv_inject_oom("crown_bab_bound", 0, 0);
    same("memory ends at the slopes", guides.at(0).root);
    test::check(aux_stat(slopes, "affine_bab_oom") == 1 &&
                    slopes.stats.count("affine_bab_crossing") == 0,
                "memory ends in the second pass of the slopes: no table");
}

/// The bounds of three roots, one pass each, in lists with room for four: what lies in the memory
/// behind the third bound, a bound of polytope 1 above the margin, verifies nothing.
void aux_check_behind(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    int open = 0;
    for (int trial = 0; trial < 20; ++trial) {
        Problem c = aux_problem(rnd, 3);
        c.p.b = c.p.b + 0.29;
        NnVerifyOptions o = aux_crown_options();
        o.crown_bab_root_steps = 0;
        o.relu_bab_crown_rounds = 0;
        o.crown_bab_memory_budget = 1;
        o.verified_margin = 0;
        std::vector<NnVerifyGuide> guides;
        priv_trace_guides(&guides);
        aux_fresh_ones() = true;
        const NnVerifyResult r = c.nn.verify(c.p, 1e6, o);
        aux_fresh_ones() = false;
        priv_trace_guides(nullptr);
        // the runs that bound all three roots, polytope 1 below the margin
        if (guides.empty() || guides[0].root.size() != 3 || guides[0].root[1] > 0) {
            continue;
        }
        ++open;
        const NnVerifyOptions theirs =
            aux_budget_options(c.nn, o, int64_t(aux_stat(r, "crown_bab_crossing")));
        aux_check_crown_run("behind the bounds", c.nn, c.p, o, seen, &theirs);
        const auto verified = double(std::count_if(guides[0].root.begin(), guides[0].root.end(),
                                                   [](double low) { return low > 0; }));
        test::check(aux_stat(r, "crown_bab_roots_verified") == verified,
                    "the roots verified are those of a bound above the margin");
    }
    test::check(open > 0, "a run leaves polytope 1 open at its root");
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
    // the network without a product against the oracle, which has crown-bab for ReLUs alone
    std::map<std::string, int> seen;
    NnVerifyOptions plain = aux_crown_options();
    plain.verified_margin = 1e3;
    aux_check_crown_run("no product", relu.nn, relu.p, plain, seen);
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
        o.crown_bab_witnesses = trial % 2; // no corner of an open node, or one
        priv_inject_oom("crown_bab_look_ahead", 0, int64_t(1) << 40);
        const NnVerifyResult r = aux_check_crown_run("no memory to look ahead", c.nn, c.p, o, seen);
        priv_inject_oom("crown_bab_look_ahead", 0, 0);
        nodes += aux_stat(r, "crown_bab_nodes");
        test::check((aux_stat(r, "crown_bab_nodes") > 0) == (aux_stat(r, "crown_bab_depth") >= 1),
                    "the depth of the nodes is in the statistics");
        test::check(aux_stat(r, "crown_bab_nodes") == 0 || aux_stat(r, "fallback_look_ahead") > 0,
                    "a look-ahead without memory is in the statistics");
    }
    test::check(nodes > 0, "the runs split neurons");
}

/// The look-ahead's two candidates of the root have four children, two a batch: its passes are the
/// second and the third, and the fourth is the search's.
void aux_check_children(oracle::Random &rnd) {
    const Problem c = aux_problem(rnd, 1);
    NnVerifyOptions o = aux_crown_options();
    o.verified_margin = 1e3;
    o.crown_bab_fsb = 2;
    o.crown_bab_batch = 2;
    // the run whose splits are the score's, the oracle's
    std::map<std::string, int> seen;
    priv_inject_oom("crown_bab_look_ahead", 0, int64_t(1) << 40);
    aux_check_crown_run("no look-ahead", c.nn, c.p, o, seen);
    priv_inject_oom("crown_bab_look_ahead", 0, 0);
    for (const int64_t before : {1, 2, 3}) {
        // the root against the oracle's; the splits of a look-ahead are not the oracle's
        std::vector<NnVerifyGuide> guides;
        priv_trace_guides(&guides);
        priv_inject_oom("crown_bab_bound", before, 1);
        const NnVerifyResult r = c.nn.verify(c.p, 1e6, o);
        priv_inject_oom("crown_bab_bound", 0, 0);
        priv_trace_guides(nullptr);
        aux_check_own_roots("memory ends in pass " + std::to_string(before + 1), guides,
                            lean::verify_crown_bab(c.nn, c.p, o, nullptr, int64_t(1) << 30));
        test::check(aux_stat(r, "fallback_look_ahead") == (before < 3 ? 1 : 0),
                    "two passes of the look-ahead after the root's: memory ends in pass " +
                        std::to_string(before + 1));
    }
}

} // namespace

// memory from new that holds ones where a test asks for it (elsewhere the checks hold as well)
#if defined(__linux__)
[[gnu::noinline]] void *operator new(std::size_t bytes) {
    void *at = std::malloc(std::max<std::size_t>(bytes, 1));
    if (!at) {
        throw std::bad_alloc();
    }
    if (aux_fresh_ones()) {
        std::fill_n(static_cast<std::int64_t *>(at), bytes / sizeof(std::int64_t), 1);
    }
    return at;
}
[[gnu::noinline]] void operator delete(void *at) noexcept { std::free(at); }
[[gnu::noinline]] void operator delete(void *at, std::size_t) noexcept { std::free(at); }
#endif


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
        test::run_case("behind the bounds", [&] { aux_check_behind(rnd); });
        test::run_case("the children of the look-ahead", [&] { aux_check_children(rnd); });
        test::run_case("the margin", [&] { aux_check_margin(rnd); });
        test::run_case("products", [&] { aux_check_products(rnd); });
        test::run_case("the look-ahead", [&] { aux_check_look_ahead(rnd); });
    });
    return test::finish("what verify does where memory ends");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

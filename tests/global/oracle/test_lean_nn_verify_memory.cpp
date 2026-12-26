// test_lean_nn_verify_memory - verify within a memory budget against CORALean
//
// NeuralNetwork::verify where a set, or crown-bab's root set, does not fit the budget and the slots
// and then the generators are halved, bit for bit against neuralNetwork.verifyZonotack and
// verifyCrownBab at the numbers that the halving must reach. The oracle's root has a slot for every
// error; a root of fewer is compared on a network where an error in the interval center gives the
// same bounds. CROWN's second round of layer bounds for the products' planes at its steps. The
// budgets of a batch: the sets and the nodes that a budget holds, and one byte less, with more
// inputs than factors and with fewer; affine-bab's table where it just fits and where not; the
// rows of a pass, whose number changes no bound. A root that fits at no size leaves the verdict
// open.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/verify_bounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A budget that no set of a test reaches.
constexpr int64_t kAll = int64_t(1) << 30;
/// Every generator or slot.
constexpr double kEvery = std::numeric_limits<double>::infinity();

/// The numbers that a set of the network holds per factor: the input's, each layer's outputs and
/// the work of the largest map.
int64_t aux_elements(const NeuralNetwork &nn) {
    int64_t elements = nn.pairs().layers.front().inputs(), work = 0;
    for (const Layer &layer : nn.pairs().layers) {
        elements += layer.outputs();
        work = std::max(work, layer.work());
    }
    return elements + work;
}

/// The bytes of a set of q factors: 4 copies of 8 bytes per factor and element.
int64_t aux_set_bytes(int64_t q, int64_t elements) { return 8 * 4 * q * elements; }

/// Of a result's statistics the count of the name, 0 if it is not there.
double aux_stat(const NnVerifyResult &r, const std::string &name) {
    const auto at = r.stats.find(name);
    return at == r.stats.end() ? 0.0 : at->second;
}


// The sets of the batch ---------------------------------------------------------------------------

/// Sets of 4 generators and 2 times 12 error slots at a budget of fewer factors: the slots halved
/// (12, 6, 3, 1, 0), then the generators (4, 2, 1).
void aux_check_sets(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {4, 12, 12, 3}, 0.5);
    NnProperty p = aux_property(rnd, 4, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.05);
    // the factors of the budget, and the slots per layer and generators that fit
    struct Budget {
        int64_t factors;
        double slots, gens;
    };
    const double every = NnVerifyOptions().num_init_gens;
    const std::vector<Budget> budgets{{27, 6, every}, {16, 6, every}, {15, 3, every}, {9, 1, every},
                                      {5, 0, every},  {3, 0, 2},      {1, 0, 1},      {0, 0, 1}};
    for (const Budget &budget : budgets) {
        NnVerifyOptions o = aux_options();
        o.input_split_heuristic = o.input_generator_heuristic = "zono-norm-gradient";
        o.approx_error_order = "length";
        o.max_verif_iter = 6;
        o.batch_memory_budget = kAll;
        NnVerifyOptions theirs = o;
        theirs.num_approx_err = budget.slots;
        theirs.num_init_gens = budget.gens;
        // a set's elements and the property's one row; at least a byte (0 is the default budget)
        o.memory_budget = std::max<int64_t>(1, aux_set_bytes(budget.factors, aux_elements(nn) + 1));
        aux_check_run("a set of " + std::to_string(budget.factors) + " factors", nn, p, o, &theirs);
    }
}


// The root of crown-bab ---------------------------------------------------------------------------

/// crown-bab in the oracle's scope, the batches of its search bounded by no budget.
NnVerifyOptions aux_crown_options() {
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.backward_bound = true;
    o.refinement_method = "crown-bab";
    o.falsification_method = "center";
    o.relu_bab_crown_iterations = 3;
    o.crown_bab_steps = 5;
    o.crown_bab_root_steps = 10;
    o.crown_bab_batch = 4;
    o.crown_bab_witnesses = 2;
    o.crown_bab_memory_budget = o.relu_bab_frontier_bytes = kAll;
    o.input_split_heuristic = o.input_generator_heuristic = "zono-norm-gradient";
    return o;
}

/// A budget of one pass: the root's generators are halved until a pass fits, and its slots are
/// the crossing neurons at that number.
void aux_check_pass(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork nn = aux_net(rnd, {4, 6, 6, 3}, 0.8);
    NnProperty p = aux_property(rnd, 4, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.2);
    for (const int64_t gens : {4, 2, 1}) {
        NnVerifyOptions o = aux_crown_options();
        o.num_init_gens = 1;
        o.relu_bab_init_gens = 4;
        o.relu_bab_memory_budget = kAll;
        NnVerifyOptions theirs = o;
        theirs.relu_bab_init_gens = double(gens);
        // a pass holds half a set
        o.batch_memory_budget = aux_set_bytes(gens, aux_elements(nn)) / 2;
        const std::string what = "a pass of " + std::to_string(gens) + " factors";
        const NnVerifyResult r = aux_check_crown_run(what, nn, p, o, seen, &theirs);
        test::check(aux_stat(r, "relu_bab_init_gens") == double(gens) &&
                        aux_stat(r, "fallback_root_budget") == 1,
                    what + ": the root's generators, less than asked for");
    }
}

/// A network whose errors do not meet before the output, and its property: two ReLU layers of two
/// neurons that cross on [-1, 1]^2, each with one input.
std::pair<NeuralNetwork, NnProperty> aux_apart() {
    const Tensor both({{1.0, 0.0}, {0.0, 0.5}});
    const NeuralNetwork nn(cora::nn::detail::Pairs{},
                           {{both, Tensor({0.0, 0.0})},
                            {Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({-0.25, -0.125})},
                            {Tensor({{1.0, 1.0}}), Tensor({0.0})}},
                           {Activation::relu, Activation::relu, Activation::identity});
    NnProperty p;
    p.lo = Tensor({{-1.0, -1.0}});
    p.hi = Tensor({{1.0, 1.0}});
    p.A = Tensor({1.0}).reshape({1, 1, 1});
    p.b = Tensor({{-0.01}});
    p.poly_case = {0};
    return {nn, p};
}

/// A budget of the root's set, and a root out of memory.
void aux_check_root() {
    const auto [nn, p] = aux_apart();
    std::map<std::string, int> seen;
    // the factors of the budget; the slots of both layers and the generators that fit
    const std::vector<std::vector<int64_t>> budgets{{6, 4, 2}, {5, 2, 2}, {3, 0, 2}, {1, 0, 1}};
    for (const std::vector<int64_t> &budget : budgets) {
        NnVerifyOptions o = aux_crown_options();
        o.relu_bab_crown_rounds = 0;
        o.num_init_gens = 1;
        o.relu_bab_init_gens = 2;
        o.batch_memory_budget = kAll;
        NnVerifyOptions theirs = o;
        theirs.relu_bab_init_gens = double(budget[2]);
        o.relu_bab_memory_budget = aux_set_bytes(budget[0], aux_elements(nn));
        const std::string what = "a root of " + std::to_string(budget[0]) + " factors";
        const NnVerifyResult r = aux_check_crown_run(what, nn, p, o, seen, &theirs);
        test::check(aux_stat(r, "relu_bab_slots") == double(budget[1]) &&
                        aux_stat(r, "relu_bab_init_gens") == double(budget[2]) &&
                        aux_stat(r, "fallback_root_budget") == (budget[0] < 6 ? 1.0 : 0.0),
                    what + ": the root's slots and generators");
    }
    // out of memory: fewer generators, then fewer slots, then no CROWN bounds
    const std::vector<std::vector<int64_t>> tries{{4, 2}, {4, 1}, {2, 1}, {0, 1}, {0, 1}};
    for (int64_t times = 0; times < int64_t(tries.size()); ++times) {
        NnVerifyOptions o = aux_crown_options();
        o.relu_bab_crown_rounds = times == 4 ? 1 : 0;
        o.num_init_gens = 1;
        o.relu_bab_init_gens = 2;
        o.batch_memory_budget = o.relu_bab_memory_budget = kAll;
        const std::vector<int64_t> &left = tries[std::size_t(times)];
        NnVerifyOptions theirs = o;
        theirs.relu_bab_crown_rounds = 0;
        theirs.relu_bab_init_gens = double(left[1]);
        priv_inject_oom("crown_bab_root", 0, times);
        const std::string what = "a root out of memory " + std::to_string(times) + " times";
        const NnVerifyResult r = aux_check_crown_run(what, nn, p, o, seen, &theirs);
        priv_inject_oom("crown_bab_root", 0, 0);
        test::check(aux_stat(r, "crown_bab_root_oom") == double(times) &&
                        aux_stat(r, "relu_bab_slots") == double(left[0]) &&
                        aux_stat(r, "relu_bab_init_gens") == double(left[1]) &&
                        aux_stat(r, "fallback_layer_bounds") == (times == 4 ? 1.0 : 0.0),
                    what + ": the root's slots and generators");
    }
}

/// A root that fits at no size, on a batch of 2 generators without slots: the batch's net stays, so
/// that out of memory nothing is left to shrink but the bounds of the layers. Its
/// errors do not meet before the output, so that slots change nothing.
void aux_check_batch_net() {
    const auto [nn, p] = aux_apart();
    std::map<std::string, int> seen;
    NnVerifyOptions o = aux_crown_options();
    o.num_init_gens = o.relu_bab_init_gens = 2;
    o.num_approx_err = 0;
    o.batch_memory_budget = kAll;
    o.relu_bab_memory_budget = 1;
    NnVerifyOptions theirs = o;
    theirs.relu_bab_crown_rounds = 0;
    priv_inject_oom("crown_bab_root", 0, 1);
    const NnVerifyResult r = aux_check_crown_run("the batch's net", nn, p, o, seen, &theirs);
    priv_inject_oom("crown_bab_root", 0, 0);
    test::check(aux_stat(r, "fallback_layer_bounds") == 1 && aux_stat(r, "fallback_root_oom") == 0,
                "a root of the batch's size is the batch's net");
}

/// The root's four generators halved for its set, and out of memory while its crossing neurons are
/// counted: on a network of four inputs whose errors do not meet before the output.
void aux_check_generators() {
    const Tensor eye({{1.0, 0, 0, 0}, {0, 1.0, 0, 0}, {0, 0, 1.0, 0}, {0, 0, 0, 1.0}});
    const NeuralNetwork nn(
        cora::nn::detail::Pairs{},
        {{eye.multiply(Tensor({{1.0}, {0.5}, {0.75}, {0.625}})), Tensor({0.0, 0.0, 0.0, 0.0})},
         {eye, Tensor({-0.25, -0.125, -0.125, -0.25})},
         {Tensor({{1.0, 1.0, 1.0, 1.0}}), Tensor({0.0})}},
        {Activation::relu, Activation::relu, Activation::identity});
    NnProperty p;
    p.lo = Tensor({{-1.0, -1.0, -1.0, -1.0}});
    p.hi = Tensor({{1.0, 1.0, 1.0, 1.0}});
    p.A = Tensor({1.0}).reshape({1, 1, 1});
    p.b = Tensor({{-0.01}});
    p.poly_case = {0};
    std::map<std::string, int> seen;
    NnVerifyOptions o = aux_crown_options();
    o.relu_bab_crown_rounds = 0;
    o.num_init_gens = 1;
    o.relu_bab_init_gens = 4;
    o.batch_memory_budget = o.relu_bab_memory_budget = kAll;
    // the run whose root has these slots and generators
    const auto run = [&](const std::string &what, const NnVerifyOptions &mine, int64_t slots,
                         int64_t gens) {
        NnVerifyOptions theirs = o;
        theirs.relu_bab_init_gens = double(gens);
        const NnVerifyResult r = aux_check_crown_run(what, nn, p, mine, seen, &theirs);
        test::check(aux_stat(r, "relu_bab_slots") == double(slots) &&
                        aux_stat(r, "relu_bab_init_gens") == double(gens),
                    what + ": the root's slots and generators");
        return r;
    };
    // the factors of the budget, the slots and the generators that fit (0: not one fits)
    const std::vector<std::vector<int64_t>> budgets{
        {12, 8, 4}, {4, 0, 4}, {3, 0, 2}, {1, 0, 1}, {0, 0, 1}};
    for (const std::vector<int64_t> &budget : budgets) {
        NnVerifyOptions mine = o;
        mine.relu_bab_memory_budget =
            std::max<int64_t>(1, aux_set_bytes(budget[0], aux_elements(nn)));
        run("a root's set of " + std::to_string(budget[0]) + " factors", mine, budget[1],
            budget[2]);
    }
    // the count after the first one: fewer generators, then no slots
    const std::vector<std::vector<int64_t>> tries{{1, 8, 2}, {2, 8, 1}, {3, 8, 1}, {1000, 0, 1}};
    for (const std::vector<int64_t> &left : tries) {
        priv_inject_oom("relu_bab_crossing", 1, left[0]);
        const std::string what = "a count out of memory " + std::to_string(left[0]) + " times";
        const NnVerifyResult r = run(what, o, left[1], left[2]);
        priv_inject_oom("relu_bab_crossing", 0, 0);
        test::check(aux_stat(r, "fallback_root_oom") > 0, what + ": a smaller root");
    }
    // the root's pass: half the generators each time, then half the slots
    const std::vector<std::vector<int64_t>> passes{{1, 8, 2}, {2, 8, 1}, {3, 4, 1}, {5, 0, 1}};
    for (const std::vector<int64_t> &left : passes) {
        priv_inject_oom("crown_bab_root", 0, left[0]);
        const std::string what = "a root's pass out of memory " + std::to_string(left[0]);
        const NnVerifyResult r = run(what, o, left[1], left[2]);
        priv_inject_oom("crown_bab_root", 0, 0);
        test::check(aux_stat(r, "crown_bab_root_oom") == double(left[0]), what + ": each time");
    }
}


// The second round of CROWN's bounds --------------------------------------------------------------

/// The layers' bounds of the round for the products' planes, at its own number of steps; a share
/// of 0 leaves the first round's.
void aux_check_planes(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.2);
    for (const double share : {0.0, 1.0}) {
        NnVerifyOptions o = aux_crown_options();
        o.crown_product_steps = 1;
        o.crown_product_max_share = share;
        o.relu_bab_crown_iterations = 1;
        o.crown_product_iterations = 4;
        NnVerifyOptions theirs = o;
        theirs.relu_bab_crown_iterations = share > 0 ? 4 : 1;
        const std::string what = share > 0 ? "the planes' round" : "no time for the planes";
        const NnVerifyResult r = aux_check_crown_run(what, nn, p, o, seen, &theirs);
        test::check(aux_stat(r, "crown_product_planes") == share, what + ": in the statistics");
    }
}


// The batches of a budget -------------------------------------------------------------------------

/// The numbers that a pass of the network holds per row or factor, the maps' work of all layers.
int64_t aux_pass_elements(const NeuralNetwork &nn) {
    int64_t elements = nn.pairs().layers.front().inputs();
    for (const Layer &layer : nn.pairs().layers) {
        elements += layer.outputs() + layer.work();
    }
    return elements;
}

/// The sets of a batch: `sets` times a set's bytes hold them, one byte less holds one set less. The
/// network with more inputs than the set has factors, with as many, and with fewer; polytopes of
/// two rows and a convolution's patches count too.
void aux_check_batch(oracle::Random &rnd) {
    struct Setting {
        std::string what;
        NeuralNetwork nn;
        int64_t n, m, neurons; ///< inputs, outputs, ReLU neurons per layer
        double gens, slots;
    };
    const std::vector<Setting> settings{
        {"9 inputs, 2 factors", aux_net(rnd, {9, 4, 3}, 0.5), 9, 3, 4, 2, 0},
        {"9 inputs, 3 factors", aux_net(rnd, {9, 4, 3}, 0.5), 9, 3, 4, 1, 2},
        {"3 inputs, 11 factors", aux_net(rnd, {3, 8, 3}, 0.5), 3, 3, 8, kEvery, kEvery},
        {"3 inputs, 2 factors", aux_net(rnd, {3, 8, 3}, 0.5), 3, 3, 8, 2, 0},
        {"49 inputs, 5 factors", aux_conv_net(rnd, 7, 1, 3), 49, 3, 0, 5, 0}};
    std::map<std::string, int> seen;
    for (const Setting &s : settings) {
        for (const int64_t rows : {1, 2}) {
            NnProperty p = aux_property(rnd, s.n, s.m, 2, 0.2, rows, 0.0);
            // no set is verified: every batch is full, with points of the attacks and without
            const double least = aux_least_row(rnd, s.nn, p);
            NnVerifyOptions o = aux_options();
            o.verified_margin = 1e3;
            o.input_split_heuristic = o.input_generator_heuristic = "zono-norm-gradient";
            o.approx_error_order = "length";
            o.num_init_gens = s.gens;
            o.num_approx_err = s.slots;
            o.mini_batch_size = 100;
            o.max_verif_iter = 5;
            o.memory_budget = kAll;
            const int64_t factors =
                std::min<int64_t>(s.n, s.gens < 100 ? int64_t(s.gens) : s.n) +
                std::min<int64_t>(s.neurons, s.slots < 100 ? int64_t(s.slots) : s.neurons);
            // the two cases' polytopes of `rows` rows count for every set
            const int64_t set = aux_set_bytes(factors, aux_elements(s.nn) + 2 * rows);
            for (const int64_t sets : {1, 2, 3}) {
                for (const int64_t less : {0, 1}) {
                    NnVerifyOptions theirs = o;
                    theirs.mini_batch_size = std::max<int64_t>(1, sets - less);
                    o.batch_memory_budget = sets * set - less;
                    const std::string what = s.what + ", " + std::to_string(rows) + " rows, " +
                                             std::to_string(sets) + " sets less " +
                                             std::to_string(less) + " bytes";
                    for (const double gap : {-9.0, -0.02, 0.05}) {
                        p.b = p.b.full_like(p.b.shape(), least + gap);
                        ++seen[aux_check_run(what, s.nn, p, o, &theirs)];
                    }
                }
            }
        }
    }
    test::check(seen["sat"] > 9 && seen["unknown"] > 9, "budgets with a point found, and without");
}

/// A batch that runs out of memory: half of it, rounded up, goes on from the same sets, so the run
/// is the oracle's at that batch from the start. A set that does not fit alone stays open.
void aux_check_back_off(oracle::Random &rnd) {
    for (int trial = 0; trial < 4; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 4, 3}, 0.6);
        // six cases, so that the first batch is full; no set is verified, no point is found
        const NnProperty p = aux_property(rnd, 3, 3, 6, 0.2, 1, -9.0);
        NnVerifyOptions o = aux_options();
        o.verified_margin = 1e3;
        o.mini_batch_size = 5;
        o.max_verif_iter = 5;
        for (const int64_t times : {1, 2}) {
            NnVerifyOptions theirs = o;
            theirs.mini_batch_size = times == 1 ? 3 : 2;
            priv_inject_oom("zonotack_batch", 0, times);
            aux_check_run("out of memory " + std::to_string(times) + " times", nn, p, o, &theirs);
            priv_inject_oom("zonotack_batch", 0, 0);
        }
        // 150 ReLU rows that do not fit: 100, 10, 1 and none, the batches as without
        NnVerifyOptions rows = o;
        rows.num_relu_constraints = 150;
        ZonotackTrace fewer, none;
        aux_check_run("no ReLU rows", nn, p, o);
        priv_trace_zonotack(&none);
        nn.verify(p, 1e6, o);
        priv_trace_zonotack(&fewer);
        priv_inject_oom("zonotack_batch", 0, 4);
        const NnVerifyResult back = nn.verify(p, 1e6, rows);
        priv_inject_oom("zonotack_batch", 0, 0);
        priv_trace_zonotack(nullptr);
        test::check(aux_stat(back, "fallback_relu_rows") == 4, "four times fewer ReLU rows");
        test::check(fewer.lower.size() == none.lower.size(), "the batches of no ReLU rows");
        for (std::size_t i = 0; i < std::min(fewer.lower.size(), none.lower.size()); ++i) {
            oracle::check("a batch after four times fewer ReLU rows", fewer.lower[i],
                          none.lower[i]);
        }
        // one set that never fits: open, where the oracle verifies every set
        NnProperty far = p;
        far.b = p.b.full_like(p.b.shape(), -50.0);
        o.verified_margin = 0;
        o.max_verif_iter = 20;
        test::check(aux_check_run("sets far away", nn, far, o) == "unsat", "all sets verified");
        priv_inject_oom("zonotack_batch", 0, 1000);
        const NnVerifyResult r = nn.verify(far, 1e6, o);
        priv_inject_oom("zonotack_batch", 0, 0);
        test::check(r.status == "unknown", "a set that never fits: " + r.status);
    }
}

/// The nodes of crown-bab's batch, 8 bytes for 16 numbers per row and element of a pass and 12 per
/// crossing neuron, on more inputs than factors and on fewer.
void aux_check_nodes(oracle::Random &rnd) {
    for (const int64_t n : {2, 9}) {
        int batches = 0;
        const NeuralNetwork nn = aux_net(rnd, {n, 5, 5, 3}, 0.8);
        for (const int64_t rows : {1, 2}) {
            std::map<std::string, int> seen;
            NnProperty p = aux_property(rnd, n, 3, 1, 0.5, rows, 0.0);
            p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - (rows == 1 ? 0.05 : 0.01));
            // the bytes of a node, from a run without a limit
            NnVerifyOptions o = aux_crown_options();
            o.num_init_gens = 1;
            o.relu_bab_init_gens = 2;
            o.crown_bab_batch = 100;
            o.batch_memory_budget = o.relu_bab_memory_budget = kAll;
            const std::string at = std::to_string(n) + " inputs, " + std::to_string(rows) + " rows";
            const NnVerifyResult all = aux_check_crown_run(at + ", any batch", nn, p, o, seen);
            const auto crossing = int64_t(aux_stat(all, "crown_bab_crossing"));
            const int64_t node = 8 * rows * (16 * aux_pass_elements(nn) + 12 * crossing);
            // so many nodes just fit, or one byte too few
            for (const int64_t nodes : {1, 2, 4, 5}) {
                for (const int64_t less : {0, 1}) {
                    NnVerifyOptions theirs = o;
                    theirs.crown_bab_batch = std::max<int64_t>(1, nodes - less);
                    o.crown_bab_memory_budget = nodes * node - less;
                    const NnVerifyResult r =
                        aux_check_crown_run(at + ", " + std::to_string(nodes) + " nodes less " +
                                                std::to_string(less) + " bytes",
                                            nn, p, o, seen, &theirs);
                    // a run that ends at the root has no batch
                    const double batch = aux_stat(r, "crown_bab_batch");
                    test::check(batch == 0 || batch == double(theirs.crown_bab_batch),
                                at + ": the batch of the statistics");
                    batches += batch > 0;
                }
            }
        }
        test::check(batches >= 8, std::to_string(n) + " inputs: crown-bab searches in " +
                                      std::to_string(batches) + " runs");
    }
}

/// affine-bab: its table of U crossing neurons takes 32 U n bytes for n factors; where it does not
/// fit, crown-bab alone searches. A batch holds as many nodes as fit at 96 n bytes, at least two.
/// The table's rows come from passes of one row or of several.
void aux_check_table(oracle::Random &rnd) {
    int tables = 0, passes = 0;
    for (const int64_t inputs : {2, 9}) {
        const NeuralNetwork nn = aux_net(rnd, {inputs, 6, 5, 3}, 0.8);
        for (const std::string slopes : {"crown", "chord"}) {
            std::map<std::string, int> seen;
            NnProperty p = aux_property(rnd, inputs, 3, 1, 0.5, 1, 0.0);
            p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.1);
            NnVerifyOptions o = aux_crown_options();
            o.num_init_gens = 1;
            o.relu_bab_init_gens = 2;
            o.affine_bab = true;
            o.affine_bab_slopes = slopes;
            o.crown_bab_batch = o.affine_bab_batch = 100;
            o.batch_memory_budget = o.relu_bab_memory_budget = kAll;
            const std::string at = std::to_string(inputs) + " inputs, " + slopes;
            const NnVerifyResult all = aux_check_crown_run(at + ", any batch", nn, p, o, seen);
            const auto U = int64_t(aux_stat(all, "affine_bab_crossing"));
            const int64_t n = inputs + U, table = 32 * U * n, element = aux_pass_elements(nn);
            test::check(U > 3, at + ": the table has rows");
            // the least budget of the table, then budgets of a number of nodes, and a byte less
            std::vector<int64_t> budgets{table};
            for (int64_t nodes = U / 3 + 1; nodes < U / 3 + 4; ++nodes) {
                budgets.push_back(96 * n * nodes);
            }
            for (const int64_t budget : budgets) {
                for (const int64_t less : {0, 1}) {
                    const int64_t bytes = budget - less;
                    o.crown_bab_memory_budget = bytes;
                    const NnVerifyOptions theirs = aux_budget_options(nn, o, U);
                    const NnVerifyResult r = aux_check_crown_run(
                        at + ", " + std::to_string(bytes) + " bytes", nn, p, o, seen, &theirs);
                    test::check((aux_stat(r, "fallback_affine_inapplicable") > 0) !=
                                    theirs.affine_bab,
                                at + ": the table fits as computed");
                    tables += int(theirs.affine_bab);
                    passes += int(bytes / (256 * element) < 5);
                }
            }
        }
    }
    test::check(tables > 16 && passes > 8, "tables, and layers whose rows take several passes");
}

/// The open nodes of crown-bab and affine-bab: as many as the search holds at most just fit, and
/// with one byte less it ends open, at the oracle's node.
void aux_check_frontier(oracle::Random &rnd) {
    int cut = 0, whole = 0;
    for (int trial = 0; trial < 8; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
        const int64_t rows = 1 + trial % 2;
        NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, rows, 0.0);
        p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.03);
        NnVerifyOptions o = aux_crown_options();
        o.crown_bab_witnesses = 0;
        o.affine_bab = trial % 4 >= 2;
        std::map<std::string, int> seen;
        const NnVerifyResult all = aux_check_crown_run("any frontier", nn, p, o, seen);
        // a node of crown-bab: its splits, slopes, multipliers and two numbers
        const auto crossing = int64_t(aux_stat(all, "crown_bab_crossing"));
        const int64_t node = 8 * (crossing + 2 * rows * crossing + 2);
        std::vector<int64_t> limits;
        if (const auto peak = int64_t(aux_stat(all, "crown_bab_frontier_peak")); peak > 0) {
            limits.push_back(peak * node);
        }
        // a node of affine-bab at depth d takes 24 (d + 1) bytes
        const auto held = int64_t(aux_stat(all, "affine_bab_frontier_peak"));
        for (int64_t d = 1; held > 0 && d <= int64_t(aux_stat(all, "affine_bab_depth")); ++d) {
            limits.push_back(held * 24 * (d + 1));
        }
        for (const int64_t limit : limits) {
            for (const int64_t less : {0, 1}) {
                o.relu_bab_frontier_bytes = limit - less;
                const NnVerifyResult r = aux_check_crown_run(
                    "a frontier of " + std::to_string(limit - less) + " bytes", nn, p, o, seen,
                    nullptr, (limit - less) / std::max<int64_t>(1, node));
                (aux_stat(r, "crown_bab_frontier_cut") > 0 ? cut : whole) += 1;
            }
        }
    }
    test::check(cut >= 3 && whole >= 3, "searches that the frontier ends (" + std::to_string(cut) +
                                            "), and not (" + std::to_string(whole) + ")");
}

/// A batch of children that runs out of memory: its parents again, half the batch at a time, as
/// the oracle at that batch; one node alone leaves the verdict open.
void aux_check_children(oracle::Random &rnd) {
    int halved = 0, open = 0;
    for (int trial = 0; trial < 8; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
        NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
        p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.03);
        NnVerifyOptions o = aux_crown_options();
        o.crown_bab_witnesses = 0;
        std::map<std::string, int> seen;
        const NnVerifyResult all = aux_check_crown_run("no limit", nn, p, o, seen);
        if (aux_stat(all, "crown_bab_nodes") < 8) {
            continue;
        }
        // the first pass is the root's; batches of 8 nodes, then of 4
        NnVerifyOptions theirs = o;
        o.crown_bab_batch = 8;
        theirs.crown_bab_batch = 4;
        priv_inject_oom("crown_bab_bound", 1, 1);
        const NnVerifyResult r =
            aux_check_crown_run("children out of memory", nn, p, o, seen, &theirs);
        priv_inject_oom("crown_bab_bound", 0, 0);
        halved += aux_stat(r, "crown_bab_batch") == 4 ? 1 : 0;
        // the search's root, or its children, at no size: open, whatever the oracle verifies
        for (const int64_t passes : {0, 1}) {
            priv_inject_oom("crown_bab_bound", passes, 1000);
            const NnVerifyResult none = nn.verify(p, 1e6, o);
            priv_inject_oom("crown_bab_bound", 0, 0);
            test::check(none.status == "unknown" && aux_stat(none, "crown_bab_oom") > 0,
                        "the search leaves open what fits at no size: " + none.status);
        }
        open += all.status == "unsat" ? 1 : 0;
    }
    test::check(halved >= 3 && open >= 1, "searches at half the batch (" + std::to_string(halved) +
                                              "), and verified ones left open (" +
                                              std::to_string(open) + ")");
}

/// crown-bab without a root at any size: nothing is bounded, the verdict stays open. The oracle has
/// no missing root: compared is its verdict, with its root, at a margin that no bound reaches.
void aux_check_rootless(oracle::Random &rnd) {
    for (const int64_t cases : {1, 2}) {
        const NeuralNetwork nn = aux_net(rnd, {2, 4, 3}, 0.5);
        const NnProperty p = aux_property(rnd, 2, 3, cases, 0.3, 1, -9.0);
        NnVerifyOptions o = aux_crown_options();
        o.verified_margin = 1e3;
        std::map<std::string, int> seen;
        aux_check_crown_run("a margin out of reach", nn, p, o, seen);
        test::check(seen["unknown"] == 1, "the oracle's verdict stays open");
        // every pass of the root runs out of memory
        priv_inject_oom("crown_bab_root", 0, 1000);
        const NnVerifyResult r = nn.verify(p, 1e6, o);
        priv_inject_oom("crown_bab_root", 0, 0);
        test::check(aux_stat(r, "crown_bab_root_oom") > 1 && r.status == "unknown",
                    "without a root the verdict " + r.status + " is the oracle's unknown");
        // two polytopes, and every pass of their roots out of memory, down to one row: no bound
        NnProperty two = p;
        two.poly_case.insert(two.poly_case.end(), p.poly_case.begin(), p.poly_case.end());
        two.A = Tensor::concat({p.A, p.A}, 0);
        two.b = Tensor::concat({p.b, p.b}, 0);
        o.crown_bab_steps = o.crown_bab_root_steps = 0;
        aux_check_crown_run("two at a margin out of reach", nn, two, o, seen);
        test::check(seen["unknown"] == 2, "the oracle's verdict of two stays open");
        priv_inject_oom("crown_bab_roots", 0, 1000);
        const NnVerifyResult none = nn.verify(two, 1e6, o);
        priv_inject_oom("crown_bab_roots", 0, 0);
        test::check(aux_stat(none, "crown_bab_oom") > 1 && none.status == "unknown" &&
                        aux_stat(none, "crown_bab_roots_verified") == 0,
                    "without the roots' bounds the verdict " + none.status +
                        " is the oracle's unknown");
    }
}

/// Polytopes of one row (two are the same) and of two: affine-bab takes those of one row. Out of
/// memory at its slopes or its table the run is that of crown-bab alone, at the roots it is the
/// same with fewer rows.
void aux_check_affine(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    std::map<std::string, int> ran;
    int two_rows = 0;
    for (int trial = 0; trial < 8; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
        const NnProperty one = aux_property(rnd, 3, 3, 1, 0.6, 2, 0.0);
        const double far = aux_least_row(rnd, nn, one) - (trial % 2 == 0 ? 0.3 : 1.0);
        NnProperty p = one;
        p.poly_case = {0, 0, 0, 0};
        p.A = Tensor::concat({one.A, one.A, one.A * 0.5, one.A}, 0);
        p.b = Tensor({{far, INFINITY}, {far, far}, {far, INFINITY}, {far, INFINITY}});
        // the memory ends at each place that the affine forms need, or at none
        NnVerifyOptions o = aux_crown_options();
        o.affine_bab = true;
        NnVerifyOptions alone = o;
        alone.affine_bab = false;
        for (const std::string site :
             {"", "affine_bab_slopes", "affine_bab_table", "crown_bab_roots"}) {
            const bool affine = site.empty() || site == "crown_bab_roots";
            priv_inject_oom(site, 0, site.empty() ? 0 : 1);
            const NnVerifyResult r =
                aux_check_crown_run("polytopes of one row and two, out of memory at '" + site + "'",
                                    nn, p, o, seen, affine ? &o : &alone);
            priv_inject_oom(site, 0, 0);
            ran[site] += aux_stat(r, affine ? "affine_bab_verified" : "fallback_affine_oom") > 0;
            // the polytope of two rows has no affine form (the check has no oracle number)
            two_rows += site.empty() && aux_stat(r, "fallback_affine_inapplicable") == 1;
        }
    }
    for (const auto &[site, runs] : ran) {
        test::check(runs > 0, "no run out of memory at '" + site + "'");
    }
    test::check(two_rows > 0, "a polytope of two rows is counted as one without an affine form");
}


// The loops that make a net smaller ---------------------------------------------------------------

/// A budget that no size fits ends the halving at the smallest size, by each budget in turn: a set
/// of the batch, a pass over relu-bab's and crown-bab's root, the root set, a row of the roots.
void aux_check_ends() {
    oracle::Random rnd(7);
    const NeuralNetwork nn = aux_net(rnd, {4, 4, 3}, 0.8);
    NnProperty p = aux_property(rnd, 4, 3, 2, 0.5, 1, 0.0);
    p.lo = p.lo.slice(0, 0, 1);
    p.hi = p.hi.slice(0, 0, 1);
    p.poly_case = {0, 0};
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.5);
    NnVerifyOptions all = aux_crown_options();
    all.num_init_gens = 1;
    all.relu_bab_init_gens = 4;
    all.memory_budget = all.batch_memory_budget = all.relu_bab_memory_budget = kAll;
    all.max_verif_iter = 2;
    std::map<std::string, int> seen;
    // a set of a byte: no slot and one generator, the oracle's run at these
    NnVerifyOptions set = aux_options();
    set.input_split_heuristic = set.input_generator_heuristic = "zono-norm-gradient";
    set.approx_error_order = "length";
    set.max_verif_iter = 2;
    set.batch_memory_budget = kAll;
    NnVerifyOptions least = set;
    least.num_init_gens = 1;
    least.num_approx_err = 0;
    set.memory_budget = 1;
    {
        const oracle::Watchdog guard("a set of a byte");
        nn.verify(p, 1e6, set);
    }
    aux_check_run("a set of a byte", nn, p, set, &least);
    // a pass and a root of a byte: one generator, the oracle's run at that
    NnVerifyOptions pass = all, root = all, one = all;
    pass.batch_memory_budget = 1;
    root.relu_bab_memory_budget = 1;
    one.relu_bab_init_gens = 1;
    for (const auto &[what, o] : std::map<std::string, NnVerifyOptions>{
             {"a pass of a byte", pass}, {"a root of a byte", root}}) {
        {
            const oracle::Watchdog guard(what);
            nn.verify(p, 1e6, o);
        }
        aux_check_crown_run(what, nn, p, o, seen, &one);
    }
    // no memory for any pass over the rows of the two roots: open, as at the oracle's margin
    all.verified_margin = 1e3;
    all.crown_bab_steps = all.crown_bab_root_steps = 0;
    aux_check_crown_run("two roots at a margin out of reach", nn, p, all, seen);
    const oracle::Watchdog guard("roots out of memory");
    priv_inject_oom("crown_bab_roots", 0, int64_t(1) << 40);
    const NnVerifyResult r = nn.verify(p, 1e6, all);
    priv_inject_oom("crown_bab_roots", 0, 0);
    test::check(aux_stat(r, "crown_bab_oom") >= 3, "roots out of memory: both rows, then one each");
    test::check(r.status == "unknown" && seen["unknown"] > 0,
                "roots out of memory: the verdict is the oracle's unknown");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            test::run_case("ends", aux_check_ends);
            test::run_case("sets", [&] { aux_check_sets(rnd); });
            test::run_case("batches", [&] { aux_check_batch(rnd); });
            test::run_case("smaller batches", [&] { aux_check_back_off(rnd); });
        }
    });
    // the searches over the ReLU splits
    oracle::run("neuralNetwork.verifyCrownBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            test::run_case("a pass", [&] { aux_check_pass(rnd); });
            test::run_case("a root", aux_check_root);
            test::run_case("the batch's net", aux_check_batch_net);
            test::run_case("a root's generators", aux_check_generators);
            test::run_case("no root", [&] { aux_check_rootless(rnd); });
            test::run_case("the planes", [&] { aux_check_planes(rnd); });
            test::run_case("nodes", [&] { aux_check_nodes(rnd); });
            test::run_case("the frontier", [&] { aux_check_frontier(rnd); });
            test::run_case("the children", [&] { aux_check_children(rnd); });
            test::run_case("tables", [&] { aux_check_table(rnd); });
            test::run_case("affine forms", [&] { aux_check_affine(rnd); });
        }
    });
    return test::finish("verify within a memory budget against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

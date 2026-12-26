// test_lean_nn_affine_steps - the steps on the multipliers of affine-bab's nodes against CORALean
//
// The search on the root's affine forms takes the multipliers of its nodes from Polyak's steps, a
// proposal that is bounded soundly afterwards; compared here is the proposal itself. The bounds of
// the root's two children after 0 to 6 steps against the oracle's own steps
// (neuralNetwork.verifyCrownBab without a guide), bit for bit on lean, and the nodes and the
// verdict of whole searches. Without an oracle number: a step of the line search on a network
// whose breakpoints are known, and what a search costs: the read of the clock at which a deadline
// ends it, its reads and its allocations where a part fills its batch.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/crown_bab

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/verify.h"
#include "held_memory.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "step_clock.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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

/// The root of a property's interval: the network with a generator per input and error, its
/// recorded propagation and the table of its crossing neurons at the chords.
struct Root {
    ZonoNet net;
    Tensor x, r;
    ZonoPropagation out;
    AffineTable table;

    Root(const NeuralNetwork &nn, const NnProperty &p, int64_t max_bytes = int64_t(1) << 30)
        : net(nn, kInf, kInf, "bounds", "length"), x((p.lo + p.hi) * 0.5), r((p.hi - p.lo) * 0.5) {
        const ZonoInput in = net.input_zonotope(x, r);
        out = net.forward(in.c, in.dr, in.G, x.zeros_like({1, 0}), nullptr, true);
        table = priv_affine_table(out, net, ZonoBounds{}, x, r, {}, max_bytes);
    }
};

/// affine-bab at the zonotope's bounds and the chords, `polyak` steps a node.
NnVerifyOptions aux_affine_options(int64_t polyak) {
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.refinement_method = "crown-bab";
    o.falsification_method = "center";
    o.relu_bab_crown_rounds = 0;
    o.crown_bab_steps = 1;
    o.crown_bab_root_steps = 1;
    o.affine_bab = true;
    o.affine_bab_slopes = "chord";
    o.affine_bab_polyak = polyak;
    o.verified_margin = 0; // that of priv_affine_node_bounds, which has no options
    return o;
}

/// The oracle's search on the affine forms with its own steps, none where there is none.
std::vector<std::vector<double>> aux_own_nodes(const NeuralNetwork &nn, const NnProperty &p,
                                               const NnVerifyOptions &o) {
    const lean::NnCrownBabRun run = lean::verify_crown_bab(nn, p, o, nullptr, int64_t(1) << 30);
    for (const NnVerifyGuide &g : run.searches) {
        if (g.affine) {
            return g.bounds;
        }
    }
    return {};
}

/// What a run of the search costs: its reads of the clock and its allocations, each 0 where
/// the program does not count them (step_clock.h, held_memory.h).
struct Cost {
    int64_t reads = 0, allocations = 0;
};

/// One search from the property's root (its table within `max_bytes`) at `o`: the same nodes
/// closed as in the oracle's at `theirs_o`, and the same verdict. Returns what this run costs.
Cost aux_check_search(const std::string &what, const NeuralNetwork &nn, const NnProperty &p,
                      const NnVerifyOptions &theirs_o, const AffineBabOptions &o,
                      int64_t max_bytes = int64_t(1) << 30) {
    std::vector<NnVerifyGuide> guides(1);
    std::map<std::string, double> stats;
    int verdict = 0;
    const auto search = [&] {
        const Root root(nn, p, max_bytes);
        test::check(root.table.applicable, what + ": the table fits");
        priv_trace_guides(&guides);
        verdict = priv_affine_bab(root.table, root.out, root.net, ZonoBounds{}, p.A.squeeze(0),
                                  p.b.squeeze(0), o, stats);
        priv_trace_guides(nullptr);
    };
    // the run, counted
    Cost cost;
#if defined(__linux__)
    {
        const test::StepClock clock;
#if defined(CORA_TEST_OWN_NEW)
        cost.allocations = test::allocations(search);
        test::check(cost.allocations > 0, what + ": the library's allocations are seen");
#else
        search();
#endif
        cost.reads = clock.reads();
    }
    test::check(cost.reads > 0, what + ": the library's reads are seen");
#else
    search();
    printf("not counted outside Linux: %s\n", what.c_str());
#endif
    const std::vector<std::vector<double>> &mine = guides[0].bounds,
                                           theirs = aux_own_nodes(nn, p, theirs_o);
    test::check(!theirs.empty() && mine.size() == theirs.size(), what + ": the oracle's nodes");
    // a proof: as many nodes closed as a binary tree has leaves
    std::size_t closed = 0;
    for (std::size_t i = 0; i < std::min(mine.size(), theirs.size()); ++i) {
        test::check((mine[i][0] > 0) == (theirs[i][0] > 0),
                    what + ": node " + std::to_string(i) + " is closed as the oracle's");
        closed += theirs[i][0] > 0 ? 1 : 0;
    }
    test::check((verdict == 1) == (closed == theirs.size() / 2 + 1),
                what + ": the oracle's verdict");
    return cost;
}

/// The bounds of the root's two children after `polyak` steps; more steps raise some of them.
void aux_check_steps(oracle::Random &rnd) {
    int raised = 0, compared = 0;
    for (int trial = 0; trial < 6; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
        NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
        p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.3);
        const Root root(nn, p);
        const Tensor sides = Tensor({{1.0}, {-1.0}}), row = p.A.squeeze(0), at = p.b.squeeze(0);
        std::vector<double> before;
        for (const int64_t polyak : {0, 1, 2, 3, 6}) {
            const std::vector<std::vector<double>> theirs =
                aux_own_nodes(nn, p, aux_affine_options(polyak));
            if (theirs.size() < 2) {
                continue;
            }
            // the first call asks for the order of the splits too: every neuron once
            std::vector<int64_t> order;
            const std::vector<double> mine =
                priv_affine_node_bounds(root.table, root.out, root.net, ZonoBounds{}, row, at,
                                        sides, 0, polyak == 0 ? &order : nullptr, polyak)
                    .data();
            const std::string what =
                "trial " + std::to_string(trial) + ", " + std::to_string(polyak) + " steps, node ";
            for (std::size_t i = 0; i < 2; ++i) {
                oracle::check(what + std::to_string(i), mine[i] + 0.0, theirs[i][0] + 0.0);
                raised += !before.empty() && mine[i] > before[i] ? 1 : 0;
                ++compared;
            }
            before = mine;
            std::sort(order.begin(), order.end());
            test::check(polyak != 0 || (int64_t(order.size()) == root.table.U &&
                                        std::unique(order.begin(), order.end()) == order.end()),
                        what + "a split per crossing neuron");
        }
    }
    test::check(compared > 20 && raised > 5, "steps that raise the nodes' bounds");
}

/// The steps of a deeper node start at its parent's multipliers: the search closes and splits the
/// nodes that the oracle's own steps close and split, so both bound as many.
void aux_check_deeper(oracle::Random &rnd) {
    std::size_t nodes = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
        NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
        p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.05);
        const NnVerifyOptions o = aux_affine_options(1 + trial % 2);
        std::vector<NnVerifyGuide> guides;
        priv_trace_guides(&guides);
        nn.verify(p, 1e6, o);
        priv_trace_guides(nullptr);
        for (const NnVerifyGuide &g : guides) {
            if (g.affine) {
                const std::size_t theirs = aux_own_nodes(nn, p, o).size();
                nodes += g.bounds.size();
                test::check(g.bounds.size() == theirs,
                            "deeper nodes, trial " + std::to_string(trial) + ": " +
                                std::to_string(g.bounds.size()) + " nodes, the oracle's " +
                                std::to_string(theirs));
            }
        }
    }
    test::check(nodes > 100, "deeper nodes: searches with nodes");
}

/// The search without a step bounds each node at no multipliers, as the oracle's own search does.
void aux_check_no_steps(oracle::Random &rnd) {
    std::size_t nodes = 0;
    for (int trial = 0; trial < 4; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
        NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
        p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.3);
        const NnVerifyOptions o = aux_affine_options(0);
        std::vector<NnVerifyGuide> guides;
        priv_trace_guides(&guides);
        nn.verify(p, 1e6, o);
        priv_trace_guides(nullptr);
        for (const NnVerifyGuide &g : guides) {
            if (g.affine) {
                const std::vector<std::vector<double>> theirs = aux_own_nodes(nn, p, o);
                nodes += g.bounds.size();
                test::check(g.bounds == theirs, "without steps: the oracle's bound of each of " +
                                                    std::to_string(theirs.size()) + " nodes");
            }
        }
    }
    test::check(nodes > 10, "without steps: searches with nodes");
}

/// The property y > b on [-1, 1]^2.
NnProperty aux_above(double b) {
    NnProperty p;
    p.lo = Tensor({{-1, -1}});
    p.hi = Tensor({{1, 1}});
    p.A = Tensor::ones({1, 1, 1});
    p.b = Tensor({{b}});
    p.poly_case = {0};
    return p;
}

/// y = relu(x1 + 2 x2) - x1 - 8 x2: on [-1, 1]^2 one crossing neuron, least -3 on its side at most
/// 0 and -6 on the other one.
NeuralNetwork aux_one_neuron() {
    return {cora::nn::detail::Pairs{},
            {{Tensor({{1, 2}, {1, 0}, {0, 1}}), Tensor({0, 2, 2})},
             {Tensor({{1, -1, -8}}), Tensor({18.0})}},
            {Activation::relu, Activation::identity}};
}

/// The Lagrangian of the side x1 + 2 x2 <= 0 grows in the multiplier up to 4, with the breakpoints
/// 1 and 4. The eight bisections of a step from 0 end at 4^(255/256). That node is above -5, the
/// other one is not.
void aux_check_line_search() {
    const Root root(aux_one_neuron(), aux_above(-5.0));
    test::check(root.table.U == 1, "the line search: one crossing neuron");
    // one step by the line search on every node
    AffineBabOptions o;
    o.steps = 1;
    o.polyak = 0;
    // six of Polyak's steps close the same node in the oracle
    aux_check_search("the line search", aux_one_neuron(), aux_above(-5.0), aux_affine_options(6),
                     o);
    // the search's record: the multipliers of its two nodes
    std::vector<NnVerifyGuide> guides(1);
    std::map<std::string, double> stats;
    priv_trace_guides(&guides);
    const int verdict = priv_affine_bab(root.table, root.out, root.net, ZonoBounds{},
                                        Tensor({{1.0}}), Tensor({-5.0}), o, stats);
    priv_trace_guides(nullptr);
    test::check(verdict == 0 && guides[0].p.size() == 2, "the line search: two nodes, one open");
    test::check(std::abs(guides[0].p.at(0).at(0) - std::pow(4.0, 255.0 / 256.0)) < 1e-9,
                "the line search: the multiplier after eight bisections");
    // the statistics: both nodes at depth 1; the open one's two children would be held
    test::check(stats.at("affine_bab_nodes") == 2 && stats.at("affine_bab_depth") == 1,
                "the line search: the nodes' depth");
    test::check(stats.at("affine_bab_frontier_peak") == 2, "the line search: the open nodes");
}

/// The search ends at the read of the clock (step_clock.h) that shows its own deadline or the
/// net's, and as well at one half a second before that read, which no read shows. The nodes before
/// the end are the oracle's first ones.
void aux_check_deadlines(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {3, 4, 3, 3}, 0.8);
    NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.05);
    AffineBabOptions two;
    two.batch = 2;
    NnVerifyOptions theirs_o = aux_affine_options(two.polyak);
    theirs_o.affine_bab_batch = 2;
    aux_check_search("the deadlines", nn, p, theirs_o, two);
#if defined(__linux__)
    const std::vector<std::vector<double>> theirs = aux_own_nodes(nn, p, theirs_o);
    Root root(nn, p);
    // the verdict, the reads and the nodes; -1: the net's deadline in the pass before the search
    const auto run = [&](double own, double its) {
        AffineBabOptions o = two;
        o.deadline = own;
        root.net.deadline = its;
        std::vector<NnVerifyGuide> guides(1);
        std::map<std::string, double> stats;
        priv_trace_guides(&guides);
        const test::StepClock clock;
        int64_t verdict = -1;
        try {
            verdict = priv_affine_bab(root.table, root.out, root.net, ZonoBounds{}, p.A.squeeze(0),
                                      p.b.squeeze(0), o, stats);
        } catch (const Error &error) {
            test::check(is_deadline(error), "only the deadline ends the pass");
        }
        priv_trace_guides(nullptr);
        // each node of the run against the oracle's
        const std::vector<std::vector<double>> &mine = guides[0].bounds;
        bool same = mine.size() <= theirs.size();
        for (std::size_t i = 0; same && i < mine.size(); ++i) {
            same = (mine[i][0] > 0) == (theirs[i][0] > 0);
        }
        test::check(same, "the deadlines: the oracle's first nodes");
        return std::vector<int64_t>{verdict, clock.reads(), int64_t(mine.size())};
    };
    // every deadline up to the last read of the whole search
    const std::vector<int64_t> whole = run(kInf, kInf);
    test::check(whole[1] > 20, "the deadlines: a search of some batches");
    int64_t compared = 0;
    for (int64_t d = 1; d < whole[1]; ++d) {
        const std::string at = "the deadlines: read " + std::to_string(d);
        const std::vector<int64_t> own = run(double(d), kInf), its = run(kInf, double(d));
        test::check(own == run(double(d) - 0.5, kInf) && its == run(kInf, double(d) - 0.5),
                    at + ", the same end just before it");
        if (its[0] >= 0) {
            test::check(own == its, at + ", the same end at the net's deadline");
            test::check(2 * d > whole[1] || (own[0] == 0 && own[2] < int64_t(theirs.size())),
                        at + ", fewer nodes than the oracle's search");
            ++compared;
        }
    }
    test::check(compared > 5, "the deadlines: ends within the search");
#endif
}

/// A part that fills its chunk or its batch is the last one: as many reads of the clock as with
/// room for one row more, for the table's rows and for the two nodes of the oracle's proof.
void aux_check_full_parts() {
    const NeuralNetwork nn = aux_one_neuron();
    const NnProperty p = aux_above(-6.5);
    const auto reads = [&](int64_t batch, int64_t bytes) {
        AffineBabOptions o;
        o.batch = batch;
        NnVerifyOptions theirs = aux_affine_options(o.polyak);
        theirs.affine_bab_batch = batch;
        return aux_check_search("full parts", nn, p, theirs, o, bytes).reads;
    };
    // the table's one row in chunks of one row and of more
    const int64_t least = reads(3, 128);
    for (int64_t bytes = 256; bytes <= int64_t(1) << 20; bytes *= 2) {
        test::check(reads(3, bytes) == least, "full parts: one row, one chunk");
    }
    // both nodes in a batch of two and of three
    const int64_t all = int64_t(1) << 30;
    test::check(reads(2, all) == reads(3, all), "full parts: two nodes, one batch");
}

/// The order of the splits takes the neurons in parts of a batch: two neurons are one part in a
/// batch of two as in one of three, with as many allocations. The search ends at its first batch.
void aux_check_order() {
    // y = relu(x1 + 2 x2) + relu(x1 - 2 x2) - x1 is 0 at 0
    const NeuralNetwork nn(cora::nn::detail::Pairs{},
                           {{Tensor({{1, 2}, {1, -2}, {1, 0}}), Tensor({0, 0, 2})},
                            {Tensor({{1, 1, -1}}), Tensor({2.0})}},
                           {Activation::relu, Activation::identity});
    const NnProperty p = aux_above(0.5);
    test::check(Root(nn, p).table.U == 2, "the order: two crossing neurons");
    // the first run may fill a cache: it does not count
    std::vector<int64_t> counts;
    for (const int64_t batch : {2, 2, 3}) {
        AffineBabOptions o;
        o.batch = batch;
        o.frontier_bytes = 1;
        NnVerifyOptions theirs = aux_affine_options(o.polyak);
        theirs.affine_bab_batch = batch;
        theirs.relu_bab_frontier_bytes = 1;
        counts.push_back(aux_check_search("the order", nn, p, theirs, o).allocations);
    }
    test::check(counts[1] == counts[2], "the order: " + std::to_string(counts[1]) +
                                            " allocations, not " + std::to_string(counts[2]));
#if !defined(CORA_TEST_OWN_NEW)
    printf("allocations not counted: the order of the splits\n");
#endif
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
        test::run_case("no steps", [&] { aux_check_no_steps(rnd); });
        test::run_case("Polyak's steps", [&] { aux_check_steps(rnd); });
        test::run_case("deeper nodes", [&] { aux_check_deeper(rnd); });
        test::run_case("the line search", aux_check_line_search);
        test::run_case("full parts", aux_check_full_parts);
        test::run_case("the order of the splits", aux_check_order);
        test::run_case("the deadlines", [&] { aux_check_deadlines(rnd); });
    });
    return test::finish("the steps of affine-bab against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

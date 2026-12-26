// test_lean_nn_verify_branches - the branches of verify's batches on both sides of their conditions
//
// Small runs of NeuralNetwork::verify at the bounding "conzonotope" where one condition of a batch
// decides, against the oracle's neuralNetwork.verifyZonotack, bit for bit on lean: the last pass of
// the refinement, splits into one piece, a neuron cut into as many pieces as an input, the choices
// after a first check of the root, a memory budget without an error slot, slots in the order of the
// sensitivity, a hundred ReLU rows out of memory, and the batches' point of the gradient's sign,
// against the oracle's attack "fgsm".

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/verify_loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The run of verify and its record.
NnVerifyResult aux_traced(const NeuralNetwork &nn, const NnProperty &p, const NnVerifyOptions &o,
                          ZonotackTrace &trace) {
    priv_trace_zonotack(&trace);
    NnVerifyResult r = nn.verify(p, 1e6, o);
    priv_trace_zonotack(nullptr);
    return r;
}

/// The property with every offset at `b`.
NnProperty aux_at_offset(NnProperty p, double b) {
    p.b = p.b.full_like(p.b.shape(), b);
    return p;
}

/// A traced run records the choices of each batch, here of one that the check proves: no later step
/// reads the record (no oracle number but the verdict's).
void aux_check_record(const NeuralNetwork &nn, const NnProperty &base) {
    const NnProperty p = aux_at_offset(base, -1e3);
    const NnVerifyOptions o = aux_options();
    ZonotackTrace trace;
    const NnVerifyResult r = aux_traced(nn, p, o, trace);
    test::check(r.status == lean::verify_zonotack(nn, p, o, nullptr).status,
                "the record: the oracle's verdict");
    test::check(trace.x.size() == 1 && trace.choices.splits.size() == 1 &&
                    trace.choices.relu_neurons.size() == 1,
                "the record: the choices of the one batch");
}

/// The refinement's last pass needs no further propagation: with one pass there is none, so that
/// no memory for it changes nothing.
void aux_check_last_pass(const NeuralNetwork &nn, const NnProperty &p) {
    NnVerifyOptions o = aux_options();
    o.refinement_max_iter = 2;
    priv_inject_oom("zonotack_refine", 0, 1000);
    aux_check_run("one pass without a propagation", nn, p, o);
    priv_inject_oom("zonotack_refine", 0, 0);
}

/// Splits into one piece choose nothing and record nothing; into two pieces as many as asked for.
void aux_check_pieces(const NeuralNetwork &nn, const NnProperty &p) {
    for (const int64_t pieces : {1, 2}) {
        NnVerifyOptions o = aux_options();
        o.num_splits = pieces;
        o.num_neuron_splits = 2;
        o.neuron_split_heuristic = "least-unstable";
        o.num_dimensions = 1;
        o.max_verif_iter = 3;
        const std::string what = std::to_string(pieces) + " pieces";
        aux_check_run(what, nn, p, o);
        // the check has no oracle number: the choices are CORA.cpp's
        ZonotackTrace trace;
        aux_traced(nn, p, o, trace);
        const auto &sets = trace.choices.splits;
        test::check(!sets.empty() && !sets[0].empty() == (pieces > 1), what + ": the choices");
        for (const auto &set : sets.empty() ? sets : std::vector(1, sets[0])) {
            for (const std::vector<std::vector<int64_t>> &splits : set) {
                test::check(splits.size() == 3, what + ": two neurons and an input");
            }
        }
    }
}

/// The ReLU rows are chosen for each open set, as many as asked for: the run is the oracle's, the
/// number of rows is CORA.cpp's.
void aux_check_relu_rows(const NeuralNetwork &nn, const NnProperty &p) {
    for (const double rows : {3.0, std::numeric_limits<double>::infinity()}) {
        NnVerifyOptions o = aux_options();
        o.num_relu_constraints = rows;
        o.max_verif_iter = 1;
        ZonotackTrace trace;
        aux_traced(nn, p, o, trace);
        const std::string what = std::to_string(rows) + " ReLU rows";
        aux_check_run(what, nn, p, o);
        test::check(trace.relu_rows == (rows > 3 ? 16 : 3), what + ": their number");
        const auto &sets = trace.choices.relu_neurons;
        test::check(!sets.empty() && !sets[0].empty() && !sets[0][0].empty(), what + ": chosen");
    }
}

/// The set's batches against the oracle's: centers, radii and lower bounds.
void aux_check_batches(const std::string &what, const ZonotackTrace &mine,
                       const lean::NnVerifyRun &theirs) {
    test::check(mine.x.size() == theirs.batches.size(), what + ": the oracle's batches");
    for (std::size_t i = 0; i < std::min(mine.x.size(), theirs.batches.size()); ++i) {
        const std::vector<lean::NnVerifySet> &sets = theirs.batches[i];
        const int64_t B = mine.x[i].shape()[0];
        test::check(B == int64_t(sets.size()), what + ": the oracle's number of sets");
        for (int64_t j = 0; j < std::min(B, int64_t(sets.size())); ++j) {
            const std::string at = what + " " + std::to_string(i) + "." + std::to_string(j);
            const auto row = [&](const Tensor &t) {
                const Tensor one = t.slice(0, j, j + 1);
                return aux_plain(one.reshape({one.numel()}));
            };
            oracle::check(at + " x", row(mine.x[i]), sets[std::size_t(j)].x);
            oracle::check(at + " r", row(mine.r[i]), sets[std::size_t(j)].r);
            oracle::check(at + " lower", row(mine.lower[i]), sets[std::size_t(j)].lower);
        }
    }
}

/// A neuron z = x on [-1, 1] cut into four pieces, or into two or four around the middle of its
/// bounds, has the cuts of the input into as many pieces: the oracle's run on these.
void aux_check_neuron_pieces() {
    const NeuralNetwork nn(
        cora::nn::detail::Pairs{},
        {{Tensor({{1.0}}), Tensor::zeros({1})}, {Tensor({{1.0}}), Tensor::zeros({1})}},
        {Activation::relu, Activation::identity});
    NnProperty p;
    p.lo = Tensor({{-1.0}});
    p.hi = Tensor({{1.0}});
    p.A = Tensor::ones({1, 1, 1});
    p.b = Tensor({{-0.03125}});
    p.poly_case = {0};
    for (const std::string position : {"zero", "middle"}) {
        for (const int64_t pieces : {2, 4}) {
            NnVerifyOptions o = aux_options();
            o.bab_falsification_method = "center";
            o.mini_batch_size = 10;
            o.max_verif_iter = 2;
            o.num_splits = pieces;
            o.num_dimensions = 1;
            const lean::NnVerifyRun theirs = lean::verify_zonotack(nn, p, o, nullptr);
            // the neuron instead of the input
            o.num_dimensions = 0;
            o.num_neuron_splits = 1;
            o.neuron_split_heuristic = "least-unstable";
            o.neuron_split_position = position;
            ZonotackTrace mine;
            aux_traced(nn, p, o, mine);
            test::check(mine.x.size() == 2, "a neuron's pieces: two batches");
            aux_check_batches(std::to_string(pieces) + " pieces of a neuron, " + position, mine,
                              theirs);
        }
    }
}

/// The branch and bound after a first check of the root records the choices of its own batches.
void aux_check_root_first(const NeuralNetwork &nn, const NnProperty &p) {
    NnVerifyOptions o = aux_options();
    o.falsification_order = "attack-first";
    o.root_check_first = true;
    o.num_neuron_splits = 1;
    o.neuron_split_heuristic = "least-unstable";
    o.num_dimensions = 0;
    o.max_verif_iter = 4;
    aux_check_run("the root check first", nn, p, o);
}

/// A memory budget that leaves no error slot: the statistics name it, the run is the oracle's
/// without slots. Without a bound beyond the float range there is no count of such sets.
void aux_check_no_slots(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {1, 4, 4, 3}, 0.8);
    NnProperty p = aux_property(rnd, 1, 3, 1, 0.5, 1, 0.0);
    p = aux_at_offset(p, aux_least_row(rnd, nn, p) - 0.1);
    NnVerifyOptions o = aux_options(), theirs = o;
    o.memory_budget = 1;
    theirs.num_approx_err = 0;
    theirs.mini_batch_size = 1;
    aux_check_run("no error slots", nn, p, o, &theirs);
    // the check has no oracle number
    const NnVerifyResult r = nn.verify(p, 1e6, o);
    test::check(r.stats.count("slot_budget") == 1 && r.stats.at("slot_budget") == 0,
                "the budget of no slots is named");
    test::check(r.stats.count("init_gen_budget") == 0, "the input keeps its generator");
    test::check(r.stats.count("out_of_range_sets") == 0, "no set beyond the float range");
}

/// Fewer slots than errors in the order of the sensitivity, which no heuristic of the run asks for.
void aux_check_ordered_slots(const NeuralNetwork &nn, const NnProperty &p) {
    NnVerifyOptions o = aux_options();
    o.num_approx_err = 3;
    o.approx_error_order = "sensitivity*length";
    aux_check_run("three slots by the sensitivity", nn, p, o);
}

/// Out of memory with 100 ReLU rows: 10, 1 and none, then half the batch, the oracle's run.
void aux_check_rows_out_of_memory(const NeuralNetwork &nn, const NnProperty &p) {
    NnVerifyOptions o = aux_options(), theirs = o;
    o.num_relu_constraints = 100;
    theirs.mini_batch_size = 2;
    priv_inject_oom("zonotack_batch", 0, 4);
    ZonotackTrace mine;
    const NnVerifyResult r = aux_traced(nn, p, o, mine);
    priv_inject_oom("zonotack_batch", 0, 0);
    test::check(r.stats.at("fallback_relu_rows") == 3, "three times fewer ReLU rows");
    const lean::NnVerifyRun run = lean::verify_zonotack(nn, p, theirs, nullptr);
    test::check(r.status == run.status, "100 ReLU rows out of memory: the oracle's verdict");
    aux_check_batches("100 ReLU rows out of memory", mine, run);
}

/// The batches' candidates "fgsm": the root's is the point of the oracle's attack "fgsm".
void aux_check_fgsm(oracle::Random &rnd) {
    int found = 0;
    for (int trial = 0; trial < 6; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 6, 6, 3}, 0.8);
        NnProperty p = aux_property(rnd, 3, 3, 1, 0.25, 1, 0.0);
        p = aux_at_offset(p, aux_least_row(rnd, nn, p) + 0.3);
        NnVerifyOptions o = aux_options();
        o.bab_falsification_method = "fgsm";
        o.max_verif_iter = 1;
        const lean::NnPgdRun theirs = lean::verify_pgd(nn, p, o, "fgsm", 1, 100, {});
        const NnVerifyResult mine = nn.verify(p, 1e6, o);
        // the attack checks the center too, the batches only the vertex
        const Tensor center = aux_plain(((p.lo + p.hi) * 0.5).squeeze(0));
        if (!theirs.found || theirs.x.data() == center.data()) {
            continue;
        }
        ++found;
        test::check(mine.status == "sat", "fgsm: the oracle's counterexample");
        if (mine.status == "sat") {
            oracle::check("fgsm x", aux_plain(Tensor::like(p.lo, mine.x, {3})), theirs.x);
            oracle::check("fgsm y", aux_plain(Tensor::like(p.lo, mine.y, {3})), theirs.y);
        }
    }
    test::check(found > 1, "fgsm: counterexamples of the oracle");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        const NeuralNetwork nn = aux_net(rnd, {2, 8, 8, 3}, 0.6);
        const NnProperty base = aux_property(rnd, 2, 3, 1, 0.25, 1, 0.0);
        const NnProperty p = aux_at_offset(base, aux_least_row(rnd, nn, base) - 0.05);
        test::run_case("the record", [&] { aux_check_record(nn, p); });
        test::run_case("the last pass", [&] { aux_check_last_pass(nn, p); });
        test::run_case("pieces", [&] { aux_check_pieces(nn, p); });
        test::run_case("ReLU rows", [&] { aux_check_relu_rows(nn, p); });
        test::run_case("a neuron's pieces", aux_check_neuron_pieces);
        test::run_case("the root check first", [&] { aux_check_root_first(nn, p); });
        test::run_case("no error slots", [&] { aux_check_no_slots(rnd); });
        test::run_case("ordered slots", [&] { aux_check_ordered_slots(nn, p); });
        test::run_case("ReLU rows out of memory", [&] { aux_check_rows_out_of_memory(nn, p); });
        test::run_case("fgsm", [&] { aux_check_fgsm(rnd); });
    });
    return test::finish("the branches of verify's batches against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

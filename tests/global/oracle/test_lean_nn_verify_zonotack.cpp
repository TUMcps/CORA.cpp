// test_lean_nn_verify_zonotack - CORA's verify (the bounding "conzonotope") against CORALean
//
// NeuralNetwork::verify at the bounding "conzonotope" with the attack "zonotack" against the
// oracle's neuralNetwork.verifyZonotack (Float.SetBasedNet.verify, CORA.cpp's loop in its order)
// on dense ReLU chains: the verdict, the counterexample and its output, every batch the loop took
// (each set's center, radius, case and the lower bounds of the polytopes' rows of the check) and
// the counts, bit for bit on lean. The options vary the queue (batch size, front or half-half,
// prepend or append), the falsification (vertices or centers; attack-first, bound-first, the root
// check first), the input splits (input radius or the F-radius gradient, 2 or 3 pieces of 1 or 2
// dimensions) and the refinement (passes, least move); short budgets of batches.
// Also CORA's ReLU rows counted (the oracle builds none), a point interval, and out of memory in a
// batch (half the batch, or the branch and bound open) against the oracle at the batch that
// follows. The intervals are binary32, every row finite (the oracle's scope); a zero is compared as
// +0.

// Authors:       Claude Opus 5.5
// Written:       03-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every heuristic on one row of bounds against the oracle's scores: the candidates and their
/// scores bit for bit.
void aux_check_heuristics(oracle::Random &rnd) {
    const int64_t n = 7;
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        l.push_back(rnd.uniform(-1.0, 0.6));
        u.push_back(l.back() + rnd.uniform(0.1, 1.5));
    }
    // the errors and sensitivities nonnegative, the gradients of either sign
    const Tensor like = rnd.point(n);
    HeuristicInputs in{Tensor::like(like, l, {1, n}), Tensor::like(like, u, {1, n}),
                       rnd.point(n).abs().reshape({1, n}), rnd.point(n).abs().reshape({1, n}),
                       rnd.point(n).reshape({1, n})};
    for (const std::string &name : heuristic_names()) {
        for (const bool only : {false, true}) {
            const std::vector<int64_t> splits{-12, 14};
            const Tensor mine = priv_compute_heuristic(
                name, in, Tensor::like(like, {-12.0, 14.0}, {1, 2}), 10, only);
            const HeuristicInputs row{in.l.reshape({n}), in.u.reshape({n}), in.er.reshape({n}),
                                      in.sens.reshape({n}), in.grad.reshape({n})};
            const auto [score, candidate] = lean::verify_heuristic(name, row, splits, 10, only);
            // the same candidates, their scores bit for bit
            const std::vector<double> v = mine.data();
            for (int64_t i = 0; i < n; ++i) {
                const std::string at =
                    name + (only ? " unstable" : "") + " neuron " + std::to_string(i);
                test::check(std::isfinite(v[std::size_t(i)]) == candidate[std::size_t(i)],
                            at + ": a candidate as in the oracle");
                if (candidate[std::size_t(i)]) {
                    oracle::check(at, aux_plain(mine.slice(1, i, i + 1).reshape({1})),
                                  score.slice(0, i, i + 1));
                }
            }
        }
    }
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
        const NeuralNetwork small = aux_net(rnd, {2, 8, 8, 3}, 0.6);
        const NeuralNetwork wide = aux_net(rnd, {3, 12, 6, 2}, 0.5);
        // the offsets around the least sampled first row: by a margin, barely, a small corner
        const NnProperty base = aux_property(rnd, 2, 3, 1, 0.25, 1, 0.0);
        const double least = aux_least_row(rnd, small, base);
        const std::vector<std::pair<std::string, double>> offsets = {
            {"margin", least - 0.05}, {"barely", least - 0.004}, {"corner", least + 0.003}};
        for (const auto &[name, offset] : offsets) {
            NnProperty p = base;
            p.b = p.b.full_like(p.b.shape(), offset);
            NnVerifyOptions o = aux_options();
            aux_check_run("small " + name, small, p, o);
            // half from the back, appended, the gradient's splits in three pieces, two dimensions
            o.verify_dequeue_type = "half-half";
            o.verify_enqueue_type = "append";
            o.input_split_heuristic = "zono-norm-gradient";
            o.num_splits = 3;
            o.num_dimensions = 2;
            aux_check_run("small " + name + " half-half", small, p, o);
            // the centers, attack-first with the root check, more passes, a least move
            o = aux_options();
            o.bab_falsification_method = "center";
            o.falsification_order = "attack-first";
            o.root_check_first = true;
            o.refinement_max_iter = 8;
            o.refinement_min_move = 0.03;
            aux_check_run("small " + name + " center", small, p, o);
        }
        // a deeper net on a wider interval: many batches, the queue to the budget or empty
        const NeuralNetwork deep = aux_net(rnd, {4, 16, 16, 3}, 0.5);
        const NnProperty wide_box = aux_property(rnd, 4, 3, 1, 0.5, 1, 0.0);
        const double low = aux_least_row(rnd, deep, wide_box);
        for (const double offset : {low - 0.3, low - 0.05, low + 0.01}) {
            NnProperty p = wide_box;
            p.b = p.b.full_like(p.b.shape(), offset);
            NnVerifyOptions o = aux_options();
            o.max_verif_iter = 25;
            o.num_dimensions = 2;
            aux_check_run("deep " + std::to_string(offset), deep, p, o);
            o.verify_dequeue_type = "half-half";
            o.input_split_heuristic = "zono-norm-gradient";
            o.mini_batch_size = 3;
            aux_check_run("deep " + std::to_string(offset) + " gradient", deep, p, o);
        }
        // two cases of two rows each on a wider net, one pass and two passes of the refinement
        for (const double offset : {-0.5, 4.0}) {
            const NnProperty p = aux_property(rnd, 3, 2, 2, 0.2, 2, offset);
            NnVerifyOptions o = aux_options();
            o.refinement_max_iter = 1;
            aux_check_run("wide " + std::to_string(offset) + " unrefined", wide, p, o);
            o.refinement_max_iter = 2;
            o.mini_batch_size = 1;
            aux_check_run("wide " + std::to_string(offset), wide, p, o);
            // one candidate of the confirm check at most (the least loss)
            o = aux_options();
            o.max_candidates = 1;
            aux_check_run("wide " + std::to_string(offset) + " one candidate", wide, p, o);
        }
        // CORA's ReLU rows for every ReLU neuron, counted, in a run the first check decides
        {
            NnProperty p = base;
            p.b = p.b.full_like(p.b.shape(), least - 2.0);
            NnVerifyOptions o = aux_options();
            o.num_relu_constraints = std::numeric_limits<double>::infinity();
            aux_check_run("small ReLU rows", small, p, o);
        }
        // a point interval inside the verified margin: its point children kept in the queue
        {
            NnProperty p = base;
            p.hi = p.lo;
            const Tensor y = small.evaluate(p.lo);
            const Tensor row = p.A.slice(0, 0, 1).slice(1, 0, 1).reshape({1, 3});
            p.b = p.b.full_like(p.b.shape(), y.multiply(row).sum(1).item() - 0.25);
            NnVerifyOptions o = aux_options();
            o.verified_margin = 0.5;
            aux_check_run("small point", small, p, o);
        }
        // out of memory in the first batch: half the batch from then on, as the oracle at half
        {
            NnProperty p = base;
            p.b = p.b.full_like(p.b.shape(), least - 0.05);
            const NnVerifyOptions o = aux_options();
            NnVerifyOptions half = o;
            half.mini_batch_size = 2;
            priv_inject_oom("zonotack_batch", 0, 1);
            aux_check_run("small out of memory", small, p, o, &half);
            // at a batch of one, the third batch: the branch and bound ends open, the attack again
            NnVerifyOptions one = o;
            one.mini_batch_size = 1;
            NnVerifyOptions two = one;
            two.max_verif_iter = 2;
            priv_inject_oom("zonotack_batch", 2, 1);
            aux_check_run("small out of memory open", small, p, one, &two, true);
            priv_inject_oom("zonotack_batch", 0, 0);
        }
    });
    // CORA's heuristics by name
    oracle::run("neuralNetwork.verifyHeuristic", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_heuristics(rnd);
        }
    });
    return test::finish("verify's loop against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_lean_nn_verify_settings - verify at every value of its options against CORALean
//
// NeuralNetwork::verify, bit for bit on lean. Every value of every option that the latent-space
// verifier and its searches read and the oracle serves, one at a time with the others drawn; the
// heuristics through their choices, which go to the oracle. Networks whose layers without
// activation stand at the start, in the middle and several in a row, and whose last layer is a
// ReLU, and neurons with a bound of exactly 0, at every refinement and slope method. The refinement
// "naive", which the oracle has not: its pieces are the children of "zonotack" where no row of the
// polytopes bounds a factor. The slopes that relu-bab's root keeps: the best of the start and of
// every step, against the bounds that the oracle gives them. The errors "sequential" where that is
// the order of their lengths.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/verify_bounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// Of a result's statistics the count of the name, 0 if it is not there.
double aux_stat(const NnVerifyResult &r, const std::string &name) {
    const auto at = r.stats.find(name);
    return at == r.stats.end() ? 0.0 : at->second;
}

/// Sets the offset of every row to the same value.
void aux_offset(NnProperty &p, double b) { p.b = p.b.full_like(p.b.shape(), b); }


// The networks ------------------------------------------------------------------------------------

/// A network of 5 neurons a layer from 3 inputs to 3 outputs, a letter per layer: r ReLU, i none.
NeuralNetwork aux_pattern(oracle::Random &rnd, const std::string &kinds) {
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    int64_t n = 3;
    for (std::size_t k = 0; k < kinds.size(); ++k) {
        const int64_t m = k + 1 < kinds.size() ? 5 : 3;
        layers.push_back({rnd.matrix(m, n) * 0.8, rnd.point(m) * 0.1});
        acts.push_back(kinds[k] == 'r' ? Activation::relu : Activation::identity);
        n = m;
    }
    return {cora::nn::detail::Pairs{}, layers, acts};
}

/// A property of a network at every slope method and refinement, two offsets each.
void aux_check_methods(oracle::Random &rnd, const std::string &what, const NeuralNetwork &nn,
                       NnProperty p) {
    const double least = aux_least_row(rnd, nn, p);
    std::map<std::string, int> seen;
    for (const double gap : {-0.3, -0.05}) {
        aux_offset(p, least + gap);
        const std::string at = what + " " + std::to_string(gap);
        aux_check_run(at + " zonotack", nn, p, aux_options());
        // the check's slopes, and CROWN's bound in it
        NnVerifyOptions o = aux_options();
        o.bounding_method = "zonotope-alpha";
        o.backward_bound = true;
        o.alpha_iterations = 3;
        for (const std::string method : {"crown", "zonotope"}) {
            o.alpha_method = method;
            aux_check_run(at + " slopes of " + method, nn, p, o);
        }
        // the searches over the ReLU splits
        o.falsification_method = "center";
        o.relu_bab_crown_iterations = 2;
        o.refinement_method = "relu-bab";
        o.relu_bab_dual_steps = 4;
        o.relu_bab_root_steps = 4;
        o.relu_bab_faces = 3;
        o.relu_bab_witnesses = 0;
        aux_check_relu_run(at + " relu-bab", nn, p, o, seen);
        o.refinement_method = "crown-bab";
        o.crown_bab_steps = 3;
        o.crown_bab_root_steps = 4;
        o.crown_bab_batch = 4;
        o.crown_bab_witnesses = 2;
        aux_check_crown_run(at + " crown-bab", nn, p, o, seen);
        o.affine_bab = true;
        for (const std::string slopes : {"crown", "chord"}) {
            o.affine_bab_slopes = slopes;
            aux_check_crown_run(at + " affine-bab, " + slopes, nn, p, o, seen);
        }
    }
}

/// The refinements on the network, each with its slope methods, at an offset below the least row.
void aux_check_pattern(oracle::Random &rnd, const std::string &kinds) {
    const NeuralNetwork nn = aux_pattern(rnd, kinds);
    aux_check_methods(rnd, kinds, nn, aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0));
}

/// Neurons whose least or largest input is exactly 0: they do not cross, for no method. Weights
/// that are multiples of 1/8 on the box [-1/2, 1/2]^3 give these bounds without rounding.
void aux_check_touching(oracle::Random &rnd) {
    const int64_t n = 3, m = 6;
    std::vector<double> w, b;
    for (int64_t i = 0; i < m; ++i) {
        double radius = 0;
        for (int64_t j = 0; j < n; ++j) {
            w.push_back(std::round(rnd.uniform(1.0, 8.0)) / (rnd.uniform(0.0, 1.0) < 0.5 ? 8 : -8));
            radius += std::abs(w.back()) / 2;
        }
        // the largest input 0, the least input 0, and crossing neurons
        b.push_back(i < 2 ? -radius : i < 4 ? radius : 0.125);
    }
    NnProperty p = aux_property(rnd, n, 3, 1, 0.5, 1, 0.0);
    p.lo = p.lo.full_like(p.lo.shape(), -0.5);
    p.hi = p.hi.full_like(p.hi.shape(), 0.5);
    const NeuralNetwork nn{
        cora::nn::detail::Pairs{},
        std::vector<Layer>{{Tensor::like(p.lo, w, {m, n}), Tensor::like(p.lo, b, {m})},
                           {rnd.matrix(4, m) * 0.5, rnd.point(4) * 0.1},
                           {rnd.matrix(3, 4), rnd.point(3) * 0.1}},
        std::vector<Activation>{Activation::relu, Activation::relu, Activation::identity}};
    aux_check_methods(rnd, "bounds of 0", nn, p);
}


// The values of the options -----------------------------------------------------------------------

/// A change of the options by its name.
struct Change {
    std::string what;
    std::function<void(NnVerifyOptions &)> apply;
};

/// The values of the options: a list per option, of which a run takes one each. The settings that
/// belong together are one option here (a split neuron needs two pieces, for one).
std::vector<std::vector<Change>> aux_values() {
    std::vector<std::vector<Change>> all;
    // a string option, or a number, at each of its values
    const auto words = [&](const std::string &name, std::string NnVerifyOptions::*field,
                           const std::vector<std::string> &values) {
        all.emplace_back();
        for (const std::string &v : values) {
            all.back().push_back({name + " " + v, [=](NnVerifyOptions &o) { o.*field = v; }});
        }
    };
    const auto numbers = [&](const std::string &name, auto field,
                             const std::vector<double> &values) {
        all.emplace_back();
        for (const double v : values) {
            all.back().push_back({name + " " + std::to_string(v), [=](NnVerifyOptions &o) {
                                      using Number = std::decay_t<decltype(o.*field)>;
                                      o.*field = Number(v);
                                  }});
        }
    };
    // the queue and the falsification
    words("dequeue", &NnVerifyOptions::verify_dequeue_type, {"front", "half-half"});
    words("enqueue", &NnVerifyOptions::verify_enqueue_type, {"prepend", "append"});
    words("candidates", &NnVerifyOptions::bab_falsification_method, {"zonotack", "center"});
    numbers("batch", &NnVerifyOptions::mini_batch_size, {1, 2, 3, 100});
    numbers("batches", &NnVerifyOptions::max_verif_iter, {0, 1, 5});
    numbers("candidates", &NnVerifyOptions::max_candidates, {1, 2, 8});
    // the refinement
    words("order", &NnVerifyOptions::fourier_motzkin_order, {"cora", "coralean"});
    numbers("passes", &NnVerifyOptions::polytope_bound_approx_max_iter, {0, 1, 3});
    numbers("propagations", &NnVerifyOptions::refinement_max_iter, {1, 2, 3, 6});
    numbers("least move", &NnVerifyOptions::refinement_min_move, {0, 0.05, 0.5});
    numbers("margin", &NnVerifyOptions::verified_margin, {0, 1e-9, 0.1});
    numbers("ReLU rows", &NnVerifyOptions::num_relu_constraints, {0, 1, 4, kInf});
    words("ReLU rows by", &NnVerifyOptions::relu_constraint_heuristic, heuristic_names());
    // the splits: pieces of inputs, or a neuron's two sides
    words("inputs by", &NnVerifyOptions::input_split_heuristic, heuristic_names());
    all.emplace_back();
    for (const int64_t pieces : {1, 2, 3, 4}) {
        for (const int64_t dims : {1, 2, 9}) {
            all.back().push_back(
                {std::to_string(pieces) + " pieces of " + std::to_string(dims) + " inputs",
                 [=](NnVerifyOptions &o) {
                     o.num_splits = pieces;
                     o.num_dimensions = dims;
                 }});
        }
    }
    for (const std::string &heuristic : heuristic_names()) {
        for (const int64_t neurons : {1, 2}) {
            for (const bool points : {false, true}) {
                all.back().push_back(
                    {std::to_string(neurons) + " neurons by " + heuristic, [=](NnVerifyOptions &o) {
                         o.num_neuron_splits = neurons;
                         o.neuron_split_heuristic = heuristic;
                         o.num_dimensions = points ? 1 : 0;
                         o.look_ahead_candidates = points ? 1 : 3;
                         o.remember_point_splits_only = points;
                     }});
            }
        }
    }
    // the check: its bounds and the steps on the slopes
    all.emplace_back();
    all.back().push_back({"the zonotope", [](NnVerifyOptions &) {}});
    all.back().push_back({"CROWN", [](NnVerifyOptions &o) { o.backward_bound = true; }});
    for (const std::string method : {"crown", "zonotope"}) {
        for (const int64_t steps : {0, 1, 5}) {
            for (const int64_t patience : {1, 9}) {
                all.back().push_back({std::to_string(steps) + " steps on the slopes of " + method,
                                      [=](NnVerifyOptions &o) {
                                          o.bounding_method = "zonotope-alpha";
                                          o.backward_bound = patience > 1;
                                          o.alpha_method = method;
                                          o.alpha_iterations = steps;
                                          o.alpha_patience = patience;
                                          o.alpha_step_size = patience > 1 ? 0.3 : 0.05;
                                      }});
            }
        }
    }
    return all;
}

/// Every value in a run, the other options at a value drawn for it.
void aux_check_values(oracle::Random &rnd) {
    const std::vector<std::vector<Change>> all = aux_values();
    std::map<std::string, int> seen;
    for (std::size_t option = 0; option < all.size(); ++option) {
        for (const Change &value : all[option]) {
            NnVerifyOptions o = aux_options();
            std::string what = value.what;
            for (std::size_t other = 0; other < all.size(); ++other) {
                const auto n = double(all[other].size());
                const auto at = std::size_t(std::min(n - 1, std::floor(rnd.uniform(0.0, n))));
                if (other != option) {
                    all[other][at].apply(o);
                    what += ", " + all[other][at].what;
                }
            }
            value.apply(o);
            // two cases of two rows, some offsets below and some above the least value
            const NeuralNetwork nn = aux_net(rnd, {3, 5, 4, 3}, 0.7);
            NnProperty p = aux_property(rnd, 3, 3, 2, 0.4, 1, 0.0);
            aux_offset(p, aux_least_row(rnd, nn, p) + rnd.uniform(-0.6, 0.05));
            // the oracle's own scores are two; the splits that the others choose go to it
            NnVerifyOptions theirs = o;
            theirs.input_split_heuristic = "zono-norm-gradient";
            test::run_case(what, [&] { ++seen[aux_check_run(what, nn, p, o, &theirs)]; });
        }
    }
    std::printf("[unsat %d sat %d unknown %d]\n", seen["unsat"], seen["sat"], seen["unknown"]);
    test::check(seen["unsat"] > 9 && seen["sat"] > 9 && seen["unknown"] > 9,
                "the runs of the values prove, falsify and end open");
}


// The order of the errors -------------------------------------------------------------------------

/// The first slots of a layer, "sequential", are those of the longest errors where the errors fall
/// with the index: one batch of a ReLU layer of falling widths.
void aux_check_sequential() {
    const NeuralNetwork nn(
        cora::nn::detail::Pairs{},
        {{Tensor({{1, 1}, {0.75, -0.75}, {-0.5, 0.5}, {0.25, 0.25}}), Tensor({0.25, 0, 0.125, 0})},
         {Tensor({{1, -0.5, 0.75, 0.5}, {-0.25, 1, 0.5, -1}}), Tensor({0.0, 0.5})}},
        {Activation::relu, Activation::identity});
    NnProperty p;
    p.lo = Tensor({{-1, -0.75}});
    p.hi = Tensor({{0.75, 1}});
    p.A = Tensor({{1.0, -1.0}}).reshape({1, 1, 2});
    p.b = Tensor({{-1.0}});
    p.poly_case = {0};
    for (const double slots : {0.0, 1.0, 2.0, 3.0, 4.0, 9.0}) {
        NnVerifyOptions o = aux_options();
        o.num_approx_err = slots;
        o.max_verif_iter = 1;
        o.approx_error_order = "length";
        const NnVerifyOptions theirs = o;
        o.approx_error_order = "sequential";
        aux_check_run("sequential, " + std::to_string(slots) + " slots", nn, p, o, &theirs);
    }
}


// The naive refinement ----------------------------------------------------------------------------

/// The pieces of "naive": the children of one pass of "zonotack" at a margin that leaves the
/// polytopes' rows without effect, on numbers whose halves and quarters are exact.
void aux_check_naive(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {3, 5, 4, 3}, 0.7);
    NnProperty p = aux_property(rnd, 3, 3, 2, 0.5, 1, 0.0);
    // no input more than twice as wide as another: the pieces of one set are of different inputs
    p.lo = Tensor({{-1, -0.5, 0.25}, {-0.25, 0, -2}});
    p.hi = Tensor({{1, 1.25, 1.75}, {0.5, 0.875, -1}});
    aux_offset(p, aux_least_row(rnd, nn, p) - 9.0);
    std::size_t ran = 0;
    for (const int64_t pieces : {1, 2, 4}) {
        for (const int64_t dims : {0, 1, 2, 9}) {
            for (const std::string heuristic : {"input-radius", "zono-norm-gradient"}) {
                if (dims > 1 && heuristic != "input-radius") {
                    continue; // the pieces of the first input change the order of the next
                }
                NnVerifyOptions o = aux_options();
                o.input_split_heuristic = heuristic;
                o.num_splits = pieces;
                o.num_dimensions = dims;
                o.verified_margin = 1e3;
                o.max_verif_iter = dims > 1 && pieces > 2 ? 4 : 9;
                o.refinement_max_iter = 2;
                // the oracle's run is that of "zonotack"
                const NnVerifyOptions theirs = o;
                o.refinement_method = "naive";
                aux_check_run("naive, " + std::to_string(pieces) + " pieces of " +
                                  std::to_string(dims) + " by " + heuristic,
                              nn, p, o, &theirs);
                ++ran;
            }
        }
    }
    test::check(ran == 18, "the naive runs");
}

/// "naive" near the unsafe set, where "zonotack" would move the children towards it: the oracle's
/// margin alone is large. The widest input moves no output, so that its pieces all stay open.
void aux_check_naive_near(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {3, 5, 4, 3}, 0.7);
    std::vector<Layer> layers = nn.pairs().layers;
    layers[0].W = layers[0].W.multiply(Tensor({{0, 1, 1}}));
    const NeuralNetwork near(cora::nn::detail::Pairs{}, layers, nn.pairs().activations);
    NnProperty p = aux_property(rnd, 3, 3, 1, 0.25, 1, 0.0);
    p.lo = p.lo - Tensor({{0.5, 0, 0}});
    p.hi = p.hi + Tensor({{0.5, 0, 0}});
    aux_offset(p, aux_least_row(rnd, near, p) - 0.1);
    for (const int64_t pieces : {2, 4}) {
        NnVerifyOptions o = aux_options();
        o.input_split_heuristic = "input-radius";
        o.num_splits = pieces;
        o.num_dimensions = 1;
        o.max_verif_iter = 2;
        o.refinement_max_iter = 2;
        NnVerifyOptions theirs = o;
        theirs.verified_margin = 1e3;
        o.refinement_method = "naive";
        aux_check_run("naive near the unsafe set, " + std::to_string(pieces) + " pieces", near, p,
                      o, &theirs);
    }
}


// The slopes that relu-bab's root keeps -----------------------------------------------------------

/// The root's margin of relu-bab with steps on the slopes: the largest over the start and all
/// steps of the row's bound that the oracle gives them. Offsets 0, so that the bound is one sum;
/// long steps, so that the best one comes at the start, in the middle or last.
void aux_check_kept(oracle::Random &rnd) {
    std::map<std::string, int> best;
    int higher = 0;
    for (int trial = 0; trial < 24; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 5, 4, 3}, 0.8);
        const NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
        NnVerifyOptions o = aux_options();
        o.bounding_method = "zonotope-alpha";
        o.alpha_method = "zonotope";
        o.alpha_iterations = 4;
        o.alpha_patience = 9;
        o.alpha_step_size = trial % 3 == 0 ? 1.0 : trial % 3 == 1 ? 0.4 : 0.05;
        o.verified_margin = 1e3; // no step decides the row
        o.max_verif_iter = 1;
        const lean::NnVerifyRun run = lean::verify_zonotack(nn, p, o, nullptr);
        const lean::NnVerifySet &root = run.batches.at(0).at(0);
        std::vector<double> lower{root.lower.item()};
        for (const Tensor &step : root.alpha_lower) {
            lower.push_back(step.item());
        }
        test::check(lower.size() == 5, "the oracle's four steps on the slopes");
        const auto top = std::max_element(lower.begin(), lower.end());
        // relu-bab's root on the same set: no other bound, every generator and slot
        NnVerifyOptions mine = o;
        mine.refinement_method = "relu-bab";
        mine.falsification_method = "center";
        mine.relu_bab_crown_rounds = 0;
        mine.relu_bab_alpha_iterations = 4;
        mine.relu_bab_faces = 0;
        mine.relu_bab_dual_steps = 0;
        mine.relu_bab_witnesses = 0;
        const NnVerifyResult r = nn.verify(p, 1e6, mine);
        // its slots: every neuron as the oracle's, or only the crossing ones, in another order
        if (aux_stat(r, "relu_bab_slots") == 9) {
            ++best[top == lower.begin() ? "start" : top + 1 == lower.end() ? "last" : "middle"];
            oracle::check("the slopes that the root keeps", aux_stat(r, "relu_bab_root_margin"),
                          *top);
        }
        // at CROWN's bounds (the check has no oracle number): the start is a candidate
        mine.relu_bab_crown_rounds = 1;
        const double stepped = aux_stat(nn.verify(p, 1e6, mine), "relu_bab_root_margin");
        mine.relu_bab_alpha_iterations = 0;
        const double start = aux_stat(nn.verify(p, 1e6, mine), "relu_bab_root_margin");
        test::check(stepped >= start, "the slopes kept at CROWN's bounds: not below the start");
        higher += stepped > start ? 1 : 0;
    }
    test::check(best["start"] > 0 && best["middle"] > 0 && best["last"] > 0,
                "the best slopes at the start, in the middle and at the end");
    test::check(higher > 0, "slopes above the start at CROWN's bounds");
}

/// Which step's slopes the root keeps, read from the order of the splits, the largest error of the
/// lines first. Two ReLUs of x1 in [-1, 1] and x2 in [-3/4, 3/4]: the first has the larger error at
/// the chords, the second after a step on its slope, which only a row of the second output asks
/// for.
void aux_check_kept_ties() {
    const std::vector<Layer> layers = {
        {Tensor({{1, 0}, {0, 1}, {0.5, 0}}), Tensor({0, 0, 1})},
        {Tensor({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}), Tensor({0, 0, 0})}};
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers,
                           {Activation::relu, Activation::identity});
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.alpha_method = "zonotope";
    o.alpha_step_size = 0.25;
    o.refinement_method = "relu-bab";
    o.falsification_method = "center";
    o.relu_bab_order = "error";
    o.relu_bab_crown_rounds = 0;
    o.relu_bab_faces = 0;
    o.relu_bab_dual_steps = 0;
    o.relu_bab_witnesses = 0;
    std::map<std::string, int> seen;
    // the layer's neuron that the root splits first, for the polytopes' rows A and offsets b
    const auto first = [&](const Tensor &A, const std::vector<double> &b, int64_t steps,
                           bool at_start) {
        const int64_t P = A.shape()[0];
        NnProperty p;
        p.lo = Tensor({{-1, -0.75}});
        p.hi = Tensor({{1, 0.75}});
        p.A = A.reshape({P, 1, 3});
        p.b = Tensor::from_data(b, {P, 1});
        p.poly_case.assign(std::size_t(P), 0);
        o.relu_bab_alpha_iterations = steps;
        if (at_start) {
            // the oracle's root has the slopes of the start: the verdict and every node's bound
            aux_check_relu_run("the start's slopes", nn, p, o, seen);
        }
        std::vector<NnReluBabGuide> guides;
        priv_trace_relu_guides(&guides);
        nn.verify(p, 1e6, o);
        priv_trace_relu_guides(nullptr);
        test::check(!guides.empty() && guides[0].order.size() == 2, "a search of two neurons");
        return guides.empty() || guides[0].order.empty() ? -1 : guides[0].order[0][1];
    };
    // the second output alone: the step raises its bound, so its slopes stay
    const Tensor second({{0, 1, 0}});
    test::check(first(second, {-0.05}, 0, true) == 0,
                "at the chords the first neuron's error is larger");
    test::check(first(second, {-0.05}, 1, false) == 1,
                "after the step the second neuron's error is");
    // the third output, the weakest, has no crossing neuron: its bound is the same at both slopes
    const Tensor both({{0, 1, 0}, {0, 0, 1}});
    test::check(first(both, {-0.05, 0.9}, 1, true) == 0,
                "of two steps with the same bound the first");
    // without a finite bound there is no best step: the last slopes (the oracle refuses a polytope
    // without a row, so this check has no oracle number)
    test::check(first(second, {INFINITY}, 1, false) == 1,
                "without a finite bound the last step's slopes");
}

// The slots of relu-bab's root --------------------------------------------------------------------

/// relu-bab's root without slope steps: a slot per crossing neuron of a layer, the largest errors
/// first. Its margin is that of the check with the same number of slots, where the layers of a
/// network have the same number of crossing neurons (the oracle has one number for all).
void aux_check_root_slots(oracle::Random &rnd) {
    int fewer = 0;
    for (int trial = 0; trial < 700; ++trial) {
        const NeuralNetwork nn =
            trial % 2 == 0 ? aux_net(rnd, {3, 7, 3}, 0.8) : aux_net(rnd, {3, 5, 5, 3}, 0.8);
        const NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
        NnVerifyOptions o = aux_options();
        o.approx_error_order = "length";
        o.verified_margin = 1e3; // the root is searched
        o.max_verif_iter = 1;
        NnVerifyOptions mine = o;
        mine.refinement_method = "relu-bab";
        mine.falsification_method = "center";
        mine.relu_bab_crown_rounds = 0;
        mine.relu_bab_faces = 0;
        mine.relu_bab_dual_steps = 0;
        mine.relu_bab_witnesses = 0;
        std::vector<NnReluBabGuide> guides;
        priv_trace_relu_guides(&guides);
        const NnVerifyResult r = nn.verify(p, 1e6, mine);
        priv_trace_relu_guides(nullptr);
        if (guides.size() != 1) {
            continue; // a counterexample at the center
        }
        // the crossing neurons per layer
        std::map<int64_t, int64_t> per;
        for (const std::array<int64_t, 2> &neuron : guides[0].order) {
            ++per[neuron[0]];
        }
        const std::size_t layers = trial % 2 == 0 ? 1 : 2;
        const int64_t slots = per[0], width = trial % 2 == 0 ? 7 : 5;
        if (per.size() != layers || (layers == 2 && per[1] != slots)) {
            continue;
        }
        o.num_approx_err = double(slots);
        const lean::NnVerifyRun run = lean::verify_zonotack(nn, p, o, nullptr);
        oracle::check("the root's margin with " + std::to_string(slots) + " slots",
                      aux_stat(r, "relu_bab_root_margin"), run.batches.at(0).at(0).lower.item());
        fewer += slots < width ? 1 : 0;
    }
    test::check(fewer > 20, std::to_string(fewer) + " roots with fewer slots than neurons");
}


// The near sets -----------------------------------------------------------------------------------

/// ReLU rows at a network without a ReLU: there are none, so the run is the one without them. The
/// check has no oracle number, whose rows are those of ReLUs only.
void aux_check_no_relu(oracle::Random &rnd) {
    for (const Activation act : {Activation::tanh, Activation::sigmoid}) {
        const NeuralNetwork nn{cora::nn::detail::Pairs{},
                               std::vector<Layer>{{rnd.matrix(5, 3), rnd.point(5) * 0.1},
                                                  {rnd.matrix(3, 5), rnd.point(3) * 0.1}},
                               std::vector<Activation>{act, Activation::identity}};
        const NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, -9.0);
        // the sets of every batch, at no rows and at all
        std::vector<ZonotackTrace> traces(2);
        for (const std::size_t rows : {0, 1}) {
            NnVerifyOptions o = aux_options();
            o.poly_method = "bounds";
            o.verified_margin = 1e3; // no set is verified
            o.max_verif_iter = 4;
            o.num_relu_constraints = rows == 0 ? 0 : kInf;
            priv_trace_zonotack(&traces[rows]);
            nn.verify(p, 1e6, o);
            priv_trace_zonotack(nullptr);
        }
        test::check(traces[0].x.size() > 1 && traces[0].x.size() == traces[1].x.size(),
                    "the number of batches without a ReLU");
        for (std::size_t i = 0; i < std::min(traces[0].x.size(), traces[1].x.size()); ++i) {
            oracle::check("the sets without a ReLU", traces[1].x[i], traces[0].x[i]);
            oracle::check("the radii without a ReLU", traces[1].r[i], traces[0].r[i]);
        }
    }
}

/// optimize_gap: a set takes steps on its slopes where the row's bound is below 0 by at most this
/// share of the row's width. y = x1 + relu(x2) on [-1, 1]^2: the row is -1.5 to 2, so at the offset
/// -0.5 its bound is -1, 1 / 3.5 of the width below 0.
void aux_check_gap() {
    const NeuralNetwork nn(
        cora::nn::detail::Pairs{},
        {{Tensor({{1, 0}, {0, 1}}), Tensor({2, 0})}, {Tensor({{1, 1}}), Tensor({-2.0})}},
        {Activation::relu, Activation::identity});
    NnProperty p;
    p.lo = Tensor({{-1, -1}});
    p.hi = Tensor({{1, 1}});
    p.A = Tensor({1.0}).reshape({1, 1, 1});
    p.b = Tensor({{-0.5}});
    p.poly_case = {0};
    const double share = 1.0 / 3.5;
    for (const std::string method : {"crown", "zonotope"}) {
        NnVerifyOptions o = aux_options();
        o.bounding_method = "zonotope-alpha";
        o.alpha_method = method;
        o.alpha_iterations = 2;
        o.max_verif_iter = 1;
        NnVerifyOptions far = o; // no steps
        far.alpha_iterations = 0;
        const NnVerifyOptions near = o;
        for (const double gap : {0.0, std::nextafter(share, 0.0), share, 1e300}) {
            o.optimize_gap = gap;
            aux_check_run("a gap of " + std::to_string(gap), nn, p, o, gap < share ? &far : &near);
        }
    }
}


// The attack around the batches -------------------------------------------------------------------

/// The attack "zonotack" alone, before or after no batch, on one and several intervals: it takes
/// the inputs of the largest score (the oracle's only one: zono-norm-gradient) and the errors in
/// the order of the options, as the batches do.
void aux_check_attack(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    for (int trial = 0; trial < 6; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {9, 4, 4, 3}, 0.5);
        for (const int64_t cases : {1, 3}) {
            NnProperty p = aux_property(rnd, 9, 3, cases, 0.2, 1, 0.0);
            aux_offset(p, aux_least_row(rnd, nn, p) + 0.02);
            for (const double gens : {2.0, 4.0, 9.0}) {
                for (const double slots : {1.0, kInf}) {
                    // fewer generators than inputs, fewer slots than errors, and all
                    NnVerifyOptions o = aux_options();
                    o.input_split_heuristic = o.input_generator_heuristic = "zono-norm-gradient";
                    o.num_init_gens = gens;
                    o.num_approx_err = slots;
                    o.approx_error_order = trial % 2 == 0 ? "length" : "sensitivity*length";
                    o.falsification_order = trial % 3 == 0 ? "attack-first" : "bound-first";
                    // no batch: the attack alone
                    o.max_verif_iter = 0;
                    const std::string what = "the attack, " + std::to_string(cases) + " cases, " +
                                             std::to_string(gens) + " generators, " +
                                             std::to_string(slots) + " slots";
                    ++seen[aux_check_run(what, nn, p, o)];
                }
            }
        }
    }
    test::check(seen["sat"] > 9 && seen["unknown"] > 9, "attacks that find a point, and not");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_values(rnd);
            test::run_case("the order of the errors", aux_check_sequential);
            test::run_case("the naive refinement", [&] { aux_check_naive(rnd); });
            test::run_case("naive near the unsafe set", [&] { aux_check_naive_near(rnd); });
            test::run_case("the slopes that the root keeps", [&] { aux_check_kept(rnd); });
            test::run_case("steps with the same bound", aux_check_kept_ties);
            test::run_case("the slots of the root", [&] { aux_check_root_slots(rnd); });
            test::run_case("the near sets", aux_check_gap);
            test::run_case("no ReLU", [&] { aux_check_no_relu(rnd); });
            test::run_case("bounds of 0", [&] {
                for (int trial = 0; trial < 4; ++trial) {
                    aux_check_touching(rnd);
                }
            });
            test::run_case("the attack", [&] { aux_check_attack(rnd); });
        }
    });
    oracle::run("neuralNetwork.verifyCrownBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            for (const std::string kinds :
                 {"r", "rr", "ir", "ri", "iri", "irir", "riir", "iirr", "rrii", "rrr"}) {
                test::run_case(kinds, [&] { aux_check_pattern(rnd, kinds); });
            }
        }
    });
    return test::finish("verify at every value of its options against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

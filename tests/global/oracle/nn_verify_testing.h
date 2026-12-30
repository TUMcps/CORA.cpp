// nn_verify_testing - the networks, properties and the comparison of the verify oracle tests
//
// relu-bab's bound of a node is its best row's, so a change in another row is not seen. Without a
// guide CORALean splits by the last step, CORA.cpp by the best: 17 searches of verify_crown differ.
//
// Syntax:
//           NeuralNetwork nn = aux_net(rnd, {2, 8, 8, 3}, 0.6);
//           NnProperty p = aux_property(rnd, 2, 3, 1, 0.25, 1, 0.0);
//           aux_check_run("small", nn, p, aux_options());
//
// See also: oracle_testing.h, cora/global/oracle/neural_network.h

// Authors:       Claude Opus 5.5
// Written:       22-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace lean = cora::lean;
namespace oracle = test::oracle;

namespace {

using cora::DType;
using cora::Tensor;
using cora::nn::Activation;
using cora::nn::Conv2d;
using cora::nn::Conv2dOptions;
using cora::nn::HeuristicInputs;
using cora::nn::Layer;
using cora::nn::NeuralNetwork;
using cora::nn::NnLayerBounds;
using cora::nn::NnProperty;
using cora::nn::NnReluBabGuide;
using cora::nn::NnVerifyGuide;
using cora::nn::NnVerifyOptions;
using cora::nn::NnVerifyResult;
using cora::nn::priv_crossing;
using cora::nn::priv_trace_guides;
using cora::nn::priv_trace_layer_bounds;
using cora::nn::priv_trace_relu_guides;
using cora::nn::priv_trace_zonotack;
using cora::nn::ReLU;
using cora::nn::vnncomp_options;
using cora::nn::ZonoInput;
using cora::nn::ZonoLayerRecord;
using cora::nn::ZonoNet;
using cora::nn::ZonoPropagation;
using cora::nn::ZonotackTrace;

// The networks and properties of the tests

/// The dense ReLU chain of the layer sizes, the identity last.
NeuralNetwork aux_net(oracle::Random &rnd, const std::vector<int64_t> &sizes, double scale) {
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        layers.push_back(
            {rnd.matrix(sizes[k + 1], sizes[k]) * scale, rnd.point(sizes[k + 1]) * 0.1});
        acts.push_back(k + 2 < sizes.size() ? Activation::relu : Activation::identity);
    }
    return {cora::nn::detail::Pairs{}, layers, acts};
}

/// A residual ReLU network from 3 inputs to 3 outputs: kind 0 an identity and a mapped skip of the
/// input, 1 layers that read the input with several residuals (two of one output), 2 two blocks.
[[maybe_unused]] NeuralNetwork aux_graph_net(oracle::Random &rnd, int kind) {
    // a layer of random weights and a mapped skip of one
    const auto layer = [&](int64_t m, int64_t n, double scale) {
        return Layer{rnd.matrix(m, n) * scale, rnd.point(m) * 0.1};
    };
    const auto map = [&](int64_t m, int64_t n, double scale) {
        return std::make_shared<Layer>(layer(m, n, scale));
    };
    const Activation R = Activation::relu, I = Activation::identity;
    // by kind: the skips of one network
    if (kind % 3 == 0) {
        Layer l0 = layer(5, 3, 0.8), l1 = layer(5, 5, 0.6), l2 = layer(3, 5, 0.7);
        l1.residuals = {{0, nullptr}};
        l2.residuals = {{-1, map(3, 3, 0.5)}};
        return {cora::nn::detail::Pairs{}, {l0, l1, l2}, {R, R, I}};
    }
    if (kind % 3 == 1) {
        Layer l0 = layer(4, 3, 0.8), l1 = layer(5, 3, 0.8), l2 = layer(4, 5, 0.6),
              l3 = layer(3, 4, 0.7);
        l1.source = -1;
        l2.residuals = {{0, nullptr}, {0, map(4, 4, 0.3)}, {-1, map(4, 3, 0.4)}};
        l3.residuals = {{1, map(3, 5, 0.3)}, {2, map(3, 4, 0.2)}};
        return {cora::nn::detail::Pairs{}, {l0, l1, l2, l3}, {R, R, R, I}};
    }
    Layer l0 = layer(4, 3, 0.8), l1 = layer(4, 4, 0.6), l2 = layer(4, 4, 0.6),
          l3 = layer(4, 4, 0.6), l4 = layer(4, 4, 0.6), l5 = layer(3, 4, 0.8);
    l2.residuals = {{0, nullptr}};
    l4.residuals = {{2, map(4, 4, 0.5)}};
    return {cora::nn::detail::Pairs{}, {l0, l1, l2, l3, l4, l5}, {R, R, R, R, R, I}};
}

/// The values as binary32 numbers.
Tensor aux_binary32(const Tensor &t) {
    std::vector<double> v = t.data();
    for (double &x : v) {
        x = double(float(x));
    }
    return Tensor::like(t, v, t.shape());
}

/// A property of `cases` intervals of half-width `w` around random centers, with the polytopes
/// `y_0 - y_j <= offset` per case (K = 1) or the two rows of y_0 <= offset and -y_1 <= offset.
NnProperty aux_property(oracle::Random &rnd, int64_t n, int64_t m, int64_t cases, double w,
                        int64_t K, double offset) {
    NnProperty p;
    const Tensor c = aux_binary32(rnd.matrix(cases, n) * 0.25);
    p.lo = aux_binary32(c - w);
    p.hi = aux_binary32(c + w);
    // the polytopes, one per case
    std::vector<double> A, b;
    for (int64_t k = 0; k < cases; ++k) {
        p.poly_case.push_back(k);
        std::vector<double> rows(std::size_t(K * m), 0.0);
        if (m == 1) {
            rows.assign(std::size_t(K), 1.0);
        } else if (K == 1) {
            rows[0] = 1.0;
            rows[std::size_t(1 + k % (m - 1))] = -1.0;
        } else {
            rows[0] = 1.0;
            rows[std::size_t(m + 1)] = -1.0;
        }
        A.insert(A.end(), rows.begin(), rows.end());
        for (int64_t r = 0; r < K; ++r) {
            b.push_back(offset);
        }
    }
    // as (P, K, m) and (P, K)
    const auto P = int64_t(p.poly_case.size());
    p.A = Tensor::like(c, A, {P, K, m});
    p.b = Tensor::like(c, b, {P, K});
    return p;
}

/// The least first row A_0 y of the first polytope over random points of the first interval.
double aux_least_row(oracle::Random &rnd, const NeuralNetwork &nn, const NnProperty &p) {
    const int64_t n = p.lo.shape()[1], m = p.A.shape()[2];
    std::vector<double> u;
    u.reserve(std::size_t(4000 * n));
    for (int64_t i = 0; i < 4000 * n; ++i) {
        u.push_back(rnd.uniform(0.0, 1.0));
    }
    const Tensor lo = p.lo.slice(0, 0, 1), hi = p.hi.slice(0, 0, 1);
    const Tensor x = lo + (hi - lo).multiply(Tensor::like(lo, u, {4000, n}));
    const Tensor row = p.A.slice(0, 0, 1).slice(1, 0, 1).reshape({1, m});
    return nn.evaluate(x).multiply(row).sum(1).min().item();
}

/// CORA's verify at the bounding "conzonotope" in the oracle's scope.
[[maybe_unused]] NnVerifyOptions aux_options() {
    NnVerifyOptions o;
    o.outward_rounding = "off"; // as CORALean: to nearest
    o.bounding_method = "conzonotope";
    o.refinement_method = "zonotack";
    o.falsification_method = "zonotack";
    o.falsification_order = "bound-first";
    o.input_split_heuristic = "input-radius";
    o.fourier_motzkin_order = "coralean";
    o.exact_backprop = false;
    o.dtype = DType::float64;
    o.mini_batch_size = 4;
    o.max_verif_iter = 12;
    o.polytope_bound_approx_max_iter = 3;
    o.refinement_max_iter = 3;
    return o;
}

/// A value of CORA.cpp as the oracle prints it: a zero as +0.
Tensor aux_plain(const Tensor &t) { return t + 0.0; }

/// The number of neurons with ReLU rows and of split neurons of each open set, as many as asked for
/// and at most those that cross 0: the oracle takes our choices, one left out shows in no bound.
/// Only for the sets that hold no split neuron yet, with a generator for every error.
[[maybe_unused]] void aux_check_choices(const std::string &what, const NeuralNetwork &nn,
                                        const NnVerifyOptions &o, const ZonotackTrace &trace) {
    if (std::isfinite(o.num_init_gens) || std::isfinite(o.num_approx_err)) {
        return;
    }
    const ZonoNet net(nn, o.num_init_gens, o.num_approx_err, o.poly_method, o.approx_error_order);
    const std::size_t batches = o.num_neuron_splits > 0 ? 1 : trace.choices.relu_neurons.size();
    for (std::size_t i = 0; i < std::min(batches, trace.excluded.size()); ++i) {
        const auto &relus = trace.choices.relu_neurons[i], &splits = trace.choices.splits[i];
        const std::vector<int64_t> open = (1.0 - trace.excluded[i].min(1)).nonzero();
        // the steps on the slopes may close more sets, or a point ends the batch
        if (splits.size() != open.size()) {
            continue;
        }
        // the crossing neurons of each open set
        const ZonoInput in = net.input_zonotope(trace.x[i].take(open, 0), trace.r[i].take(open, 0));
        const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
        std::vector<int64_t> crossing(open.size(), 0);
        for (const ZonoLayerRecord &rec : out.layers) {
            const std::vector<double> n = (priv_crossing(rec.l, rec.u) + 0.0).sum(1).data();
            for (std::size_t j = 0; j < open.size(); ++j) {
                crossing[j] += int64_t(n[j]);
            }
        }
        for (std::size_t j = 0; j < open.size(); ++j) {
            const auto rows = j < relus.size() ? int64_t(relus[j].size()) : 0;
            test::check(rows == std::min(trace.relu_rows, crossing[j]),
                        what + ": a set's neurons with ReLU rows");
            const auto neurons =
                std::count_if(splits[j].begin(), splits[j].end(),
                              [](const std::vector<int64_t> &split) { return split.size() == 2; });
            const int64_t asked = o.num_splits > 1 ? o.num_neuron_splits : 0;
            test::check(neurons == std::min(asked, crossing[j]), what + ": a set's split neurons");
        }
    }
}

/// The polytopes that set j of batch i excluded, against the oracle's lower bounds of the set: one
/// of another case, or one with a row above the margin.
[[maybe_unused]] void aux_check_excluded(const std::string &at, const ZonotackTrace &trace,
                                         std::size_t i, int64_t j, const lean::NnVerifySet &set,
                                         const std::vector<int64_t> &poly_case, double margin) {
    const std::vector<double> lower = set.lower.data();
    const Tensor &excluded = trace.excluded[i];
    const std::vector<double> mine = excluded.slice(0, j, j + 1).data();
    const std::size_t P = poly_case.size(), K = lower.size() / P;
    bool same = mine.size() == P;
    for (std::size_t p = 0; p < P && same; ++p) {
        bool out = poly_case[p] != set.box_case;
        for (std::size_t r = 0; r < K; ++r) {
            out = out || lower[p * K + r] > margin;
        }
        same = (mine[p] > 0) == out;
    }
    test::check(same, at + ": excludes the polytopes of the oracle's lower bounds");
}

/// The rows' lower bounds of set j of batch i after each step on the slopes, against the oracle's.
/// CROWN's bound (`crown`) takes the open rows of the whole batch at once, the oracle those of the
/// set: compared are the rows of the polytopes that the check left open for this set.
[[maybe_unused]] void aux_check_alpha_lower(const std::string &at, const ZonotackTrace &trace,
                                            std::size_t i, int64_t j,
                                            const std::vector<Tensor> &theirs, bool crown) {
    const std::vector<double> closed = trace.excluded[i].slice(0, j, j + 1).data();
    std::size_t step = 0;
    for (const ZonotackTrace::AlphaStep &mine : trace.alpha[i]) {
        const auto set = std::find(mine.sets.begin(), mine.sets.end(), j);
        if (set == mine.sets.end()) {
            continue;
        }
        const std::string what = at + " slope step " + std::to_string(step);
        if (step < theirs.size()) {
            // the set's rows, CROWN's only of the polytopes still open
            const int64_t k = set - mine.sets.begin(), K = mine.lower.shape()[2];
            const Tensor row = mine.lower.slice(0, k, k + 1);
            std::vector<int64_t> rows;
            for (int64_t r = 0; r < row.numel(); ++r) {
                if (!crown || closed[std::size_t(r / K)] == 0) {
                    rows.push_back(r);
                }
            }
            oracle::check(what, aux_plain(row.reshape({row.numel()}).take(rows, 0)),
                          theirs[step].take(rows, 0));
        }
        ++step;
    }
    test::check(step == theirs.size(), at + ": " + std::to_string(step) +
                                           " steps on the slopes, the oracle's " +
                                           std::to_string(theirs.size()));
}

/// The bounds of the layers' inputs of every interval, before and after CROWN's rounds, and those
/// of the zonotope propagated at the latter.
[[maybe_unused]] void aux_check_layer_bounds(const std::string &what,
                                             const std::vector<NnLayerBounds> &mine,
                                             const std::vector<NnLayerBounds> &theirs) {
    const auto layers = [&](const std::string &at, const std::vector<Tensor> &a,
                            const std::vector<Tensor> &b) {
        test::check(a.size() == b.size(), at + ": the oracle's number of ReLU layers");
        for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) {
            oracle::check(at + " layer " + std::to_string(k),
                          aux_plain(a[k].reshape({a[k].numel()})), b[k]);
        }
    };
    test::check(mine.size() == theirs.size(), what + ": the oracle's number of intervals");
    for (std::size_t i = 0; i < std::min(mine.size(), theirs.size()); ++i) {
        const std::string at = what + " interval " + std::to_string(i);
        test::check(mine[i].box_case == theirs[i].box_case, at + ": the oracle's case");
        layers(at + " zonotope l", mine[i].zonotope_l, theirs[i].zonotope_l);
        layers(at + " zonotope u", mine[i].zonotope_u, theirs[i].zonotope_u);
        layers(at + " l", mine[i].l, theirs[i].l);
        layers(at + " u", mine[i].u, theirs[i].u);
        layers(at + " enclosed l", mine[i].enclosed_l, theirs[i].enclosed_l);
        layers(at + " enclosed u", mine[i].enclosed_u, theirs[i].enclosed_u);
    }
}

/// The bounds of the roots and of every node, search by search.
[[maybe_unused]] void aux_check_searches(const std::string &what,
                                         const std::vector<NnVerifyGuide> &mine,
                                         const std::vector<NnVerifyGuide> &theirs) {
    test::check(mine.size() == theirs.size(), what + ": " + std::to_string(mine.size()) +
                                                  " searches, the oracle's " +
                                                  std::to_string(theirs.size()));
    for (std::size_t i = 0; i < std::min(mine.size(), theirs.size()); ++i) {
        const NnVerifyGuide &a = mine[i], &b = theirs[i];
        const std::string at = what + (a.affine ? " affine" : " crown") + " search " +
                               std::to_string(i) + " of polytope " + std::to_string(a.polytope);
        test::check(a.box_case == b.box_case && a.polytope == b.polytope && a.affine == b.affine &&
                        a.polytopes == b.polytopes,
                    at + ": the oracle's search");
        test::check(a.root == b.root, at + ": the oracle's bounds of the root");
        // the slopes at which the nodes are bounded: a list per row of the polytope
        for (const auto &rows : a.alpha) {
            test::check(a.polytope < 0 || rows.size() == a.root.size(),
                        at + ": slopes of each row, and of no other");
        }
        test::check(a.bounds == b.bounds, at + ": the oracle's bounds of its " +
                                              std::to_string(b.bounds.size()) + " nodes, " +
                                              std::to_string(a.bounds.size()) + " in CORA.cpp");
    }
}

/// The oracle's options for the run r of CORA.cpp at o: the margin that verify decided with, raised
/// to the rounding error that it estimates (priv_rounding_margin; the oracle has no such estimate).
[[maybe_unused]] NnVerifyOptions aux_at_margin(NnVerifyOptions o, const NnVerifyResult &r) {
    const auto at = r.stats.find("peak_rounding");
    if (at != r.stats.end()) {
        o.verified_margin = std::max(o.verified_margin, at->second);
    }
    return o;
}

/// The run of CORA.cpp against the oracle's: the verdict, the point, the batches, the counts.
/// The oracle runs at `theirs_o` and `theirs_p` (every b finite), default o and p; `open_end`: an
/// error ended the search, the batches and the queue have no count. Returns CORA.cpp's verdict.
[[maybe_unused]] std::string aux_check_run(const std::string &what, const NeuralNetwork &nn,
                                           const NnProperty &p, const NnVerifyOptions &o,
                                           const NnVerifyOptions *theirs_o = nullptr,
                                           bool open_end = false,
                                           const NnProperty *theirs_p = nullptr) {
    ZonotackTrace trace;
    priv_trace_zonotack(&trace);
    const NnVerifyResult mine = nn.verify(p, 1e6, o);
    priv_trace_zonotack(nullptr);
    if (o.refinement_method != "naive") {
        aux_check_choices(what, nn, o, trace);
    }
    // the oracle's run, at the margin that this one decided with
    const NnVerifyOptions same = aux_at_margin(theirs_o ? *theirs_o : o, mine);
    const lean::NnVerifyRun theirs =
        lean::verify_zonotack(nn, theirs_p ? *theirs_p : p, same,
                              o.refinement_method == "naive" ? nullptr : &trace.choices);
    test::check(mine.status == theirs.status,
                what + ": the verdict " + mine.status + " is the oracle's " + theirs.status);
    if (mine.status == "sat" && theirs.status == "sat") {
        const auto n = int64_t(mine.x.size()), m = int64_t(mine.y.size());
        oracle::check(what + " x", aux_plain(Tensor::like(p.lo, mine.x, {n})), theirs.x);
        oracle::check(what + " y", aux_plain(Tensor::like(p.lo, mine.y, {m})), theirs.y);
    }
    // every batch: its sets and the lower bounds of its check
    test::check(trace.x.size() == theirs.batches.size(),
                what + ": " + std::to_string(trace.x.size()) + " batches, the oracle's " +
                    std::to_string(theirs.batches.size()));
    const std::vector<int64_t> real = p.b.reshape({p.b.numel()}).isfinite().nonzero();
    for (std::size_t i = 0; i < std::min(trace.x.size(), theirs.batches.size()); ++i) {
        const std::vector<lean::NnVerifySet> &sets = theirs.batches[i];
        const int64_t B = trace.x[i].shape()[0];
        test::check(std::size_t(B) == sets.size(),
                    what + " batch " + std::to_string(i) + ": the oracle's number of sets");
        // each set's interval, its lower bounds and its case
        const std::vector<double> cases = trace.cases[i].data();
        for (int64_t j = 0; j < std::min(B, int64_t(sets.size())); ++j) {
            const std::string at =
                what + " batch " + std::to_string(i) + " set " + std::to_string(j);
            const auto row = [&](const Tensor &t) {
                const Tensor one = t.slice(0, j, j + 1);
                return aux_plain(one.reshape({one.numel()}));
            };
            oracle::check(at + " x", row(trace.x[i]), sets[std::size_t(j)].x);
            oracle::check(at + " r", row(trace.r[i]), sets[std::size_t(j)].r);
            // a row of an infinite b fills up a shorter polytope: it excludes nothing
            oracle::check(at + " lower", row(trace.lower[i]).take(real, 0),
                          sets[std::size_t(j)].lower.take(real, 0));
            test::check(int64_t(cases[std::size_t(j)]) == sets[std::size_t(j)].box_case,
                        at + ": the oracle's case");
            aux_check_excluded(at, trace, i, j, sets[std::size_t(j)], p.poly_case,
                               same.verified_margin);
            aux_check_alpha_lower(at, trace, i, j, sets[std::size_t(j)].alpha_lower,
                                  o.alpha_method == "crown");
        }
    }
    const auto stat = [&](const std::string &key) {
        const auto it = mine.stats.find(key);
        return it == mine.stats.end() ? 0.0 : it->second;
    };
    // the verified sets of a search that ended: those of the check and the empty children
    if (mine.stats.count("verified_sets") > 0) {
        test::check(stat("verified_sets") == stat("check_verified") + stat("empty_children"),
                    what + ": the number of the verified sets");
    }
    // the counts (the longest queue only of a run that ended open or verified)
    for (const auto &[key, value] : theirs.counts) {
        if (key == "queue_peak" && mine.status == "sat") {
            continue;
        }
        if (open_end && (key == "queue_peak" || key == "iterations")) {
            continue;
        }
        if (key == "refined_children" && o.refinement_method == "naive") {
            continue; // the pieces are not refined
        }
        if (key == "relu_rows") {
            test::check(double(trace.relu_rows) == value, what + ": the oracle's ReLU rows");
            continue;
        }
        const double count = stat(key);
        test::check(count == value, what + ": " + key + " " + std::to_string(count) +
                                        " is the oracle's " + std::to_string(value));
    }
    return mine.status;
}

/// CORA.cpp's crown-bab, its steps in any dtype, against the oracle's nodes at its slopes: the
/// verdict, the layers' bounds, the roots and the nodes, up to the pass's rounding.
[[maybe_unused]] void aux_check_guided_run(const std::string &what, const NeuralNetwork &nn,
                                           const NnProperty &p, const NnVerifyOptions &o) {
    std::vector<NnVerifyGuide> guides;
    std::vector<NnLayerBounds> layers;
    priv_trace_guides(&guides);
    priv_trace_layer_bounds(&layers);
    const NnVerifyResult mine = nn.verify(p, 1e6, o);
    priv_trace_guides(nullptr);
    priv_trace_layer_bounds(nullptr);
    test::check(!guides.empty() && !guides[0].bounds.empty(), what + ": a search with nodes");
    const lean::NnCrownBabRun theirs =
        lean::verify_crown_bab(nn, p, aux_at_margin(o, mine), &guides);
    aux_check_layer_bounds(what, layers, theirs.layer_bounds);
    test::check(guides.size() == theirs.searches.size(), what + ": the oracle's searches");
    // the nodes of each search, its root behind them
    for (std::size_t i = 0; i < std::min(guides.size(), theirs.searches.size()); ++i) {
        std::vector<std::vector<double>> a = guides[i].bounds, b = theirs.searches[i].bounds;
        a.push_back(guides[i].root);
        b.push_back(theirs.searches[i].root);
        test::check(a.size() == b.size(), what + ": the oracle's number of nodes");
        for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) {
            test::check(a[k].size() == b[k].size(), what + ": the oracle's rows");
            for (std::size_t r = 0; r < std::min(a[k].size(), b[k].size()); ++r) {
                oracle::check(what + ": the bounds of a node", a[k][r] + 0.0, b[k][r] + 0.0);
            }
        }
    }
    test::check(mine.status == theirs.status ||
                    (theirs.status == "unknown" && mine.status == "sat"),
                what + ": the verdict " + mine.status + " is the oracle's " + theirs.status);
}

/// The bounds of the roots against those of the oracle's own steps on the slopes: `own` is a run
/// without the guides, so a guide's slopes that the steps do not reach show here.
[[maybe_unused]] void aux_check_own_roots(const std::string &what,
                                          const std::vector<NnVerifyGuide> &mine,
                                          const lean::NnCrownBabRun &own) {
    test::check(mine.size() == own.searches.size(), what + ": the searches of the oracle's steps");
    // the roots only: without a guide the oracle's nodes can split other neurons (file description)
    for (std::size_t i = 0; i < std::min(mine.size(), own.searches.size()); ++i) {
        const std::vector<double> &a = mine[i].root, &b = own.searches[i].root;
        const std::string at = what + ": the root of search " + std::to_string(i);
        test::check(a.size() == b.size(), at + ": the rows of the oracle's steps");
        for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) {
            oracle::check(at + " at the oracle's steps", a[k] + 0.0, b[k] + 0.0);
        }
    }
}

/// The oracle's options for a run whose searches have o.crown_bab_memory_budget bytes, on polytopes
/// of one row over a root with U crossing neurons: the batches that fit, and the affine forms where
/// their table does.
[[maybe_unused]] NnVerifyOptions aux_budget_options(const NeuralNetwork &nn,
                                                    const NnVerifyOptions &o, int64_t U) {
    int64_t entries = nn.input_dim();
    for (const Layer &layer : nn.pairs().layers) {
        entries += layer.outputs() + layer.work();
    }
    const int64_t bytes = o.crown_bab_memory_budget, n = nn.input_dim() + U;
    NnVerifyOptions theirs = o;
    theirs.affine_bab = o.affine_bab && bytes >= 32 * U * n;
    theirs.affine_bab_batch =
        std::min(o.affine_bab_batch, std::max<int64_t>(2, bytes / std::max<int64_t>(1, 96 * n)));
    theirs.crown_bab_batch =
        std::min(o.crown_bab_batch, std::max<int64_t>(1, bytes / (8 * (16 * entries + 12 * U))));
    return theirs;
}

/// CORA.cpp's verify at "crown-bab" against the oracle's: the verdict, the point, the counts, the
/// bounds of the layers' inputs, of the roots and of every node. An oracle's "unknown" leaves the
/// closing attack, which the oracle does not run. The oracle runs at `theirs_o`, default o.
[[maybe_unused]] NnVerifyResult aux_check_crown_run(const std::string &what,
                                                    const NeuralNetwork &nn, const NnProperty &p,
                                                    const NnVerifyOptions &o,
                                                    std::map<std::string, int> &seen,
                                                    const NnVerifyOptions *theirs_o = nullptr,
                                                    int64_t frontier = int64_t(1) << 30) {
    // the numbers at which the steps in the search dtype end go to the oracle
    std::vector<NnVerifyGuide> guides;
    std::vector<NnLayerBounds> layers;
    priv_trace_guides(&guides);
    priv_trace_layer_bounds(&layers);
    const NnVerifyResult mine = nn.verify(p, 1e6, o);
    priv_trace_guides(nullptr);
    priv_trace_layer_bounds(nullptr);
    const NnVerifyOptions same = aux_at_margin(theirs_o ? *theirs_o : o, mine);
    const lean::NnCrownBabRun theirs = lean::verify_crown_bab(nn, p, same, &guides, frontier);
    ++seen[theirs.status];
    aux_check_layer_bounds(what, layers, theirs.layer_bounds);
    aux_check_searches(what, guides, theirs.searches);
    aux_check_own_roots(what, guides, lean::verify_crown_bab(nn, p, same, nullptr, frontier));
    test::check(mine.status == theirs.status ||
                    (theirs.status == "unknown" && mine.status == "sat"),
                what + ": the verdict " + mine.status + " is the oracle's " + theirs.status);
    // the counterexample and its output
    if (mine.status == "sat" && theirs.status == "sat") {
        const auto n = int64_t(mine.x.size()), m = int64_t(mine.y.size());
        oracle::check(what + " x", aux_plain(Tensor::like(p.lo, mine.x, {n})), theirs.x);
        oracle::check(what + " y", aux_plain(Tensor::like(p.lo, mine.y, {m})), theirs.y);
    }
    // the counts under CORA.cpp's names of the statistics
    const auto stat = [&](const std::string &key) {
        const auto it = mine.stats.find(key);
        return it == mine.stats.end() ? 0.0 : it->second;
    };
    const std::map<std::string, std::string> names = {
        {"open_polytopes", "crown_bab_open_polytopes"},
        {"nodes", "crown_bab_nodes"},
        {"verified_nodes", "crown_bab_verified_nodes"},
        {"affine_verified", "affine_bab_verified"},
        {"affine_nodes", "affine_bab_nodes"}};
    for (const auto &[key, value] : theirs.counts) {
        test::check(stat(names.at(key)) == value, what + ": " + key + " " +
                                                      std::to_string(stat(names.at(key))) +
                                                      " is the oracle's " + std::to_string(value));
    }
    // a search of CORA.cpp's where the oracle searched, to the same least root margin
    const bool searched = mine.stats.count("crown_bab_root_margin") > 0;
    test::check(searched == theirs.root_margin.has_value(), what + ": a search as the oracle's");
    if (searched && theirs.root_margin) {
        test::check(stat("crown_bab_root_margin") == *theirs.root_margin,
                    what + ": the oracle's root margin");
    }
    // the crossing neurons of a search's splits, at the oracle's bounds of the one interval
    if (theirs.layer_bounds.size() == 1) {
        const NnLayerBounds &at = theirs.layer_bounds[0];
        double crossing = 0;
        for (std::size_t k = 0; k < at.l.size(); ++k) {
            crossing += (priv_crossing(at.l[k], at.u[k]) + 0.0).sum().item();
        }
        for (const std::string name : {"crown_bab_crossing", "affine_bab_crossing"}) {
            test::check(mine.stats.count(name) == 0 || stat(name) == crossing,
                        what + ": " + name + " " + std::to_string(stat(name)) +
                            " is the number at the oracle's bounds " + std::to_string(crossing));
        }
    }
    // the crossing neurons before CROWN's rounds, at the oracle's bounds of the zonotope
    if (theirs.layer_bounds.size() == 1 && o.relu_bab_crown_rounds > 0) {
        const NnLayerBounds &at = theirs.layer_bounds[0];
        double before = 0;
        for (std::size_t k = 0; k < at.zonotope_l.size(); ++k) {
            before += (priv_crossing(at.zonotope_l[k], at.zonotope_u[k]) + 0.0).sum().item();
        }
        test::check(mine.stats.count("relu_bab_crown_crossing_before") == 0 ||
                        stat("relu_bab_crown_crossing_before") == before,
                    what + ": the crossing neurons before the rounds, the oracle's " +
                        std::to_string(before));
    }
    // the least root of the affine forms among the oracle's searches
    double affine = INFINITY;
    for (const NnVerifyGuide &g : theirs.searches) {
        affine = g.affine ? std::min(affine, g.root.at(0)) : affine;
    }
    test::check(!std::isfinite(affine) || stat("affine_bab_root_margin") == affine,
                what + ": the least root of the affine forms");
    return mine;
}

/// CORA.cpp's "relu-bab" against the oracle's at CORA.cpp's order of the splits, slopes and
/// multipliers: the verdict, the bounds of the layers' inputs, the searches and every node's bound.
[[maybe_unused]] void aux_check_relu_run(const std::string &what, const NeuralNetwork &nn,
                                         const NnProperty &p, const NnVerifyOptions &o,
                                         std::map<std::string, int> &seen) {
    std::vector<NnReluBabGuide> guides;
    std::vector<NnLayerBounds> layers;
    priv_trace_relu_guides(&guides);
    priv_trace_layer_bounds(&layers);
    const NnVerifyResult mine = nn.verify(p, 1e6, o);
    priv_trace_relu_guides(nullptr);
    priv_trace_layer_bounds(nullptr);
    const lean::NnReluBabRun theirs = lean::verify_relu_bab(nn, p, aux_at_margin(o, mine), guides);
    ++seen[theirs.status];
    // the oracle leaves out the points CORA.cpp checks on the way
    test::check(mine.status == theirs.status ||
                    (theirs.status == "unknown" && mine.status == "sat"),
                what + ": the verdict " + mine.status + " is the oracle's " + theirs.status);
    aux_check_layer_bounds(what, layers, theirs.layer_bounds);
    // the searches: each one's interval and polytope, and its number of nodes
    bool same = guides.size() == theirs.searches.size();
    for (std::size_t i = 0; i < guides.size() && same; ++i) {
        const lean::NnReluBabRun::Search &search = theirs.searches[i];
        same = guides[i].box_case == search.box_case && guides[i].polytope == search.polytope &&
               int64_t(guides[i].nodes.size()) == search.nodes;
    }
    test::check(same, what + ": the oracle's searches");
    // the bounds in the oracle's order: a node before its children, at most zero first
    std::vector<double> bounds;
    for (NnReluBabGuide &g : guides) {
        std::sort(g.nodes.begin(), g.nodes.end(), [](const auto &a, const auto &b) {
            return std::lexicographical_compare(a.path.begin(), a.path.end(), b.path.begin(),
                                                b.path.end());
        });
        for (const NnReluBabGuide::Node &node : g.nodes) {
            bounds.push_back(node.bound);
        }
    }
    test::check(bounds == theirs.bounds, what + ": the oracle's bound of each of " +
                                             std::to_string(theirs.bounds.size()) + " nodes, " +
                                             std::to_string(bounds.size()) + " in CORA.cpp");
    const auto open = mine.stats.find("relu_bab_open_polytopes");
    test::check((open == mine.stats.end() ? 0.0 : open->second) == theirs.open_polytopes,
                what + ": the oracle's open polytopes");
}

/// The preset of the benchmark, without the attack before the branch and bound, with its batches
/// bounded, and in float64: the lean backend has no float32, so the steps of the search, whose
/// numbers the theorems leave free, run in float64 and the same pass decides.
[[maybe_unused]] NnVerifyOptions aux_preset(const std::string &benchmark, int64_t batches) {
    NnVerifyOptions o = vnncomp_options(benchmark);
    o.outward_rounding = "off"; // as CORALean: to nearest
    o.falsification_order = "bound-first";
    o.falsification_method = "center";
    o.max_verif_iter = batches;
    o.dtype = DType::float64;
    return o;
}

/// A convolution chain on one channel of size x size: two 3x3 convolutions, then a linear layer.
[[maybe_unused]] NeuralNetwork aux_conv_net(oracle::Random &rnd, int64_t size, int64_t channels,
                                            int64_t outputs) {
    Conv2dOptions strided;
    strided.stride = {2, 2};
    // the sides of the two feature maps, then the kernels and the layers
    const int64_t half = (size - 3) / 2 + 1, last = half - 2;
    const Tensor K1 = rnd.matrix(channels, 9) * 0.3, K2 = rnd.matrix(2 * channels, 9) * 0.2;
    return NeuralNetwork({Conv2d(K1.reshape({channels, 1, 3, 3}),
                                 rnd.point(channels * half * half) * 0.1, {1, size, size}, strided),
                          ReLU(),
                          Conv2d(K2.reshape({2, channels, 3, 3}), rnd.point(2 * last * last) * 0.1,
                                 {channels, half, half}, {}),
                          ReLU(),
                          {rnd.matrix(outputs, 2 * last * last) * 0.2, rnd.point(outputs) * 0.1}});
}

/// The preset's runs on a network, with offsets of the first row around its least sampled value:
/// below it (to be verified), barely below and above it (falsified).
[[maybe_unused]] void aux_check_preset(oracle::Random &rnd, const std::string &benchmark,
                                       const NeuralNetwork &nn, int64_t n, int64_t m, double width,
                                       const std::vector<double> &gaps, int64_t batches,
                                       bool both = true) {
    const NnProperty base = aux_property(rnd, n, m, 1, width, 1, 0.0);
    const double least = aux_least_row(rnd, nn, base);
    std::map<std::string, int> seen;
    // one run per offset, by the comparison of the preset's refinement
    for (const double gap : gaps) {
        NnProperty p = base;
        p.b = p.b.full_like(p.b.shape(), least + gap);
        const std::string what = benchmark + " " + std::to_string(gap);
        const NnVerifyOptions o = aux_preset(benchmark, batches);
        if (o.refinement_method == "relu-bab") {
            aux_check_relu_run(what, nn, p, o, seen);
        } else if (o.refinement_method == "crown-bab") {
            aux_check_crown_run(what, nn, p, o, seen);
        } else {
            ++seen[aux_check_run(what, nn, p, o)];
        }
    }
    std::printf("[%s unsat %d sat %d unknown %d]\n", benchmark.c_str(), seen["unsat"], seen["sat"],
                seen["unknown"]);
    test::check(!both || (seen["unsat"] > 0 && seen["sat"] > 0),
                benchmark + ": a proof and a counterexample");
}

} // namespace

// ---------------------------------------  END OF CODE  ---------------------------------------- //

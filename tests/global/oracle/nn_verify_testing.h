// nn_verify_testing - the networks, properties and the comparison of the verify oracle tests
//
// Syntax:
//           NeuralNetwork nn = aux_net(rnd, {2, 8, 8, 3}, 0.6);
//           NnProperty p = aux_property(rnd, 2, 3, 1, 0.25, 1, 0.0);
//           aux_check_run("small", nn, p, aux_options());
//
// See also: oracle_testing.h, cora/global/oracle/neural_network.h

// Authors:       Claude Opus 5.5
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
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

namespace lean = cora::lean;
namespace oracle = test::oracle;

namespace {

using cora::DType;
using cora::Tensor;
using cora::nn::Activation;
using cora::nn::HeuristicInputs;
using cora::nn::Layer;
using cora::nn::NeuralNetwork;
using cora::nn::NnProperty;
using cora::nn::NnVerifyGuide;
using cora::nn::NnVerifyOptions;
using cora::nn::NnVerifyResult;
using cora::nn::priv_trace_guides;
using cora::nn::priv_trace_zonotack;
using cora::nn::ZonotackTrace;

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

/// The run of CORA.cpp against the oracle's: the verdict, the point, the batches, the counts.
/// The oracle runs at `theirs_o` (default: o); `open_end`: a branch and bound that ended in an
/// error has no count of its batches or its longest queue. Returns CORA.cpp's verdict.
[[maybe_unused]] std::string aux_check_run(const std::string &what, const NeuralNetwork &nn,
                                           const NnProperty &p, const NnVerifyOptions &o,
                                           const NnVerifyOptions *theirs_o = nullptr,
                                           bool open_end = false) {
    ZonotackTrace trace;
    priv_trace_zonotack(&trace);
    const NnVerifyResult mine = nn.verify(p, 1e6, o);
    priv_trace_zonotack(nullptr);
    const lean::NnVerifyRun theirs =
        lean::verify_zonotack(nn, p, theirs_o ? *theirs_o : o, &trace.choices);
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
            oracle::check(at + " lower", row(trace.lower[i]), sets[std::size_t(j)].lower);
            test::check(int64_t(cases[std::size_t(j)]) == sets[std::size_t(j)].box_case,
                        at + ": the oracle's case");
        }
    }
    // the counts (the longest queue only of a run that ended open or verified)
    for (const auto &[key, value] : theirs.counts) {
        if (key == "queue_peak" && mine.status == "sat") {
            continue;
        }
        if (open_end && (key == "queue_peak" || key == "iterations")) {
            continue;
        }
        if (key == "relu_rows") {
            test::check(double(trace.relu_rows) == value, what + ": the oracle's ReLU rows");
            continue;
        }
        const auto it = mine.stats.find(key);
        const double count = it == mine.stats.end() ? 0.0 : it->second;
        test::check(count == value, what + ": " + key + " " + std::to_string(count) +
                                        " is the oracle's " + std::to_string(value));
    }
    return mine.status;
}

/// CORA.cpp's verify at "crown-bab" against the oracle's: the verdict, the point, the counts. An
/// oracle's "unknown" leaves the closing attack, which the oracle does not run.
[[maybe_unused]] void aux_check_crown_run(const std::string &what, const NeuralNetwork &nn,
                                          const NnProperty &p, const NnVerifyOptions &o,
                                          std::map<std::string, int> &seen) {
    // the numbers at which the steps in the search dtype end go to the oracle
    std::vector<NnVerifyGuide> guides;
    priv_trace_guides(&guides);
    const NnVerifyResult mine = nn.verify(p, 1e6, o);
    priv_trace_guides(nullptr);
    const lean::NnCrownBabRun theirs = lean::verify_crown_bab(nn, p, o, &guides);
    ++seen[theirs.status];
    test::check(mine.status == theirs.status ||
                    (theirs.status == "unknown" && mine.status == "sat"),
                what + ": the verdict " + mine.status + " is the oracle's " + theirs.status);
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
}

} // namespace

// ---------------------------------------  END OF CODE  ---------------------------------------- //

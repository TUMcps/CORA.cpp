// test_lean_nn_verify_checks - verify's margin and the check's optional bounds against CORALean
//
// The dual certificate and CROWN's bounds of the layers' inputs, which the oracle's check has not,
// where another call of the oracle has the same numbers. Without a row (no split, no ReLU face) or
// a multiplier the dual bound is the zonotope's, so the run is the one without it, with several
// polytopes of a case of which some are excluded. The check's zonotope at CROWN's bounds is the
// root of relu-bab at the same slots (neuralNetwork.verifyReluBab). The margin of every search at
// a bound of the oracle, which is not above it, and at the next smaller number.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/verify_bounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The least first row of the outputs over the property's first interval, sampled.
double aux_least(oracle::Random &rnd, const NeuralNetwork &nn, const NnProperty &p) {
    const int64_t n = p.lo.shape()[1], m = p.A.shape()[2], S = 2000;
    std::vector<double> u(std::size_t(S * n));
    for (double &v : u) {
        v = rnd.uniform(0.0, 1.0);
    }
    const Tensor lo = p.lo.slice(0, 0, 1), hi = p.hi.slice(0, 0, 1);
    const Tensor x = lo + (hi - lo).multiply(Tensor::like(lo, u, {S, n}));
    return nn.evaluate(x)
        .multiply(p.A.slice(0, 0, 1).slice(1, 0, 1).reshape({1, m}))
        .sum(1)
        .min()
        .item();
}


// The dual certificate ----------------------------------------------------------------------------

/// Two polytopes per case, the first or the second far away or both near: the dual bound that is
/// the zonotope's closes no set of which a polytope is open.
void aux_check_dual(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    int duals = 0;
    for (int trial = 0; trial < 12; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 5, 4, 3}, 0.6);
        // the polytope of a case twice, at two offsets
        const NnProperty one = aux_property(rnd, 3, 3, 2, 0.3, 1, 0.0);
        const double least = aux_least(rnd, nn, one), far = least - 50.0;
        const double near = least + (trial % 4 == 0 ? 0.02 : -0.2);
        NnProperty p = one;
        p.poly_case = {0, 1, 0, 1};
        p.A = Tensor::concat({one.A, one.A}, 0);
        const std::array<std::array<double, 2>, 3> ends{
            {{near, far}, {far, near}, {near, near - 0.01}}};
        const std::array<double, 2> &b = ends[std::size_t(trial % 3)];
        p.b = Tensor({{b[0]}, {b[0]}, {b[1]}, {b[1]}});
        // no row at any number of steps, or rows whose multipliers stay at 0
        for (const int64_t faces : {0, 8}) {
            NnVerifyOptions o = aux_options();
            o.max_verif_iter = 6;
            const NnVerifyOptions theirs = o;
            o.dual_certificate = true;
            o.dual_relu_rows = faces;
            o.dual_iterations = faces == 0 ? 5 : 0;
            ++seen[aux_check_run("two polytopes, the dual bound of " + std::to_string(faces) +
                                     " faces",
                                 nn, p, o, &theirs)];
            // no oracle number: one batch that nothing verifies, where the bound is to be taken
            o.max_verif_iter = 1;
            o.verified_margin = 1e3;
            o.falsification_method = o.bab_falsification_method = "center";
            const NnVerifyResult r = nn.verify(p, 1e6, o);
            const bool taken = r.stats.count("dual_seconds") > 0;
            test::check(taken || r.status == "sat", "an open set without the dual bound");
            duals += taken ? 1 : 0;
        }
    }
    test::check(duals > 8, std::to_string(duals) + " runs with the dual bound");
    test::check(seen["unsat"] > 3 && seen["unknown"] + seen["sat"] > 3,
                "runs that close every set (" + std::to_string(seen["unsat"]) + "), and not");
}


// CROWN's bounds of the layers' inputs ------------------------------------------------------------

/// The check at CROWN's bounds of the layers' inputs, in one round (the oracle's only number), with
/// and without steps on the slopes: its lower bound is that of relu-bab's root, the first node of
/// each search.
void aux_check_layers(oracle::Random &rnd) {
    int compared = 0, moved = 0;
    for (int trial = 0; trial < 120; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 4, 4, 3}, 0.9);
        const NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
        NnVerifyOptions o = aux_options();
        o.approx_error_order = "length";
        o.verified_margin = 1e3; // no root is decided
        o.max_verif_iter = 1;
        // relu-bab's root, with its crossing neurons
        NnVerifyOptions root = o;
        root.refinement_method = "relu-bab";
        root.falsification_method = "center";
        root.relu_bab_crown_rounds = 1;
        root.relu_bab_crown_iterations = trial % 3 == 0 ? 0 : 3;
        root.relu_bab_faces = root.relu_bab_dual_steps = root.relu_bab_witnesses = 0;
        std::vector<NnReluBabGuide> guides;
        priv_trace_relu_guides(&guides);
        const NnVerifyResult mine = nn.verify(p, 1e6, root);
        priv_trace_relu_guides(nullptr);
        // a slot per neuron: both nets have the same slots in the same order
        const auto slots = mine.stats.find("relu_bab_slots");
        if (guides.size() != 1 || slots == mine.stats.end() || slots->second != 8) {
            continue;
        }
        const lean::NnReluBabRun theirs = lean::verify_relu_bab(nn, p, root, guides);
        // the check's bound of the one row, with CROWN's rounds and without
        const auto bound = [&](int64_t rounds) {
            NnVerifyOptions check = o;
            check.check_crown_rounds = rounds;
            check.check_crown_iterations = root.relu_bab_crown_iterations;
            check.relu_bab_crown_step = root.relu_bab_crown_step;
            ZonotackTrace trace;
            priv_trace_zonotack(&trace);
            nn.verify(p, 1e6, check);
            priv_trace_zonotack(nullptr);
            return trace.lower.at(0).item();
        };
        const double crown = bound(root.relu_bab_crown_rounds);
        oracle::check("the check at CROWN's bounds", crown, theirs.bounds.at(0));
        ++compared;
        moved += crown != bound(0) ? 1 : 0;
    }
    test::check(compared > 10 && moved > 5, std::to_string(compared) + " roots, " +
                                                std::to_string(moved) + " moved by CROWN's bounds");
}


// The margin --------------------------------------------------------------------------------------

/// Up to `count` different positive numbers of the bounds, from the first on.
std::vector<double> aux_positive(const std::vector<double> &bounds, std::size_t count) {
    std::vector<double> out;
    for (const double b : bounds) {
        const bool fresh = std::find(out.begin(), out.end(), b) == out.end();
        if (b > 0 && std::isfinite(b) && fresh && out.size() < count) {
            out.push_back(b);
        }
    }
    return out;
}

/// The margin at a bound of the oracle: the set or node of that bound is not verified, and at the
/// next smaller number it is. The bounds are those of a run in which nothing is verified; the
/// searches take no steps, so that they are the same at every margin.
void aux_check_margin(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    int margins = 0;
    for (int trial = 0; trial < 6; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 4, 4, 3}, 0.6);
        NnProperty p = aux_property(rnd, 3, 3, 1, 0.3, 1 + trial % 2, 0.0);
        p.b = p.b.full_like(p.b.shape(), aux_least(rnd, nn, p) - 1.0);
        NnVerifyOptions open = aux_options();
        open.verified_margin = 1e3;
        open.max_verif_iter = 1;
        // the run at each bound and just below it
        const auto at_bounds = [&](const std::vector<double> &bounds, NnVerifyOptions o,
                                   const auto &run) {
            for (const double b : aux_positive(bounds, 4)) {
                for (const double margin : {b, std::nextafter(b, 0.0)}) {
                    o.verified_margin = margin;
                    run(o);
                    ++margins;
                }
            }
        };
        // the check of the batches
        const lean::NnVerifyRun batches = lean::verify_zonotack(nn, p, open, nullptr);
        at_bounds(batches.batches.at(0).at(0).lower.data(), open, [&](const NnVerifyOptions &o) {
            aux_check_run("the check at a margin of its bound", nn, p, o);
        });
        // relu-bab: the root's and the nodes' bounds
        NnVerifyOptions relu = open;
        relu.refinement_method = "relu-bab";
        relu.falsification_method = "center";
        relu.relu_bab_faces = 3;
        relu.relu_bab_root_steps = relu.relu_bab_dual_steps = relu.relu_bab_witnesses = 0;
        // the slopes and multipliers at which our run bounds the nodes
        std::vector<NnReluBabGuide> guides;
        priv_trace_relu_guides(&guides);
        nn.verify(p, 1e6, relu);
        priv_trace_relu_guides(nullptr);
        const lean::NnReluBabRun nodes = lean::verify_relu_bab(nn, p, relu, guides);
        at_bounds(nodes.bounds, relu, [&](const NnVerifyOptions &o) {
            aux_check_relu_run("relu-bab at a margin of a node", nn, p, o, seen);
        });
        // crown-bab, alone and after affine-bab: the roots' and the nodes' bounds
        for (const bool affine : {false, true}) {
            NnVerifyOptions crown = open;
            crown.refinement_method = "crown-bab";
            crown.falsification_method = "center";
            crown.crown_bab_steps = crown.crown_bab_root_steps = crown.crown_bab_witnesses = 0;
            crown.crown_bab_batch = 4;
            crown.affine_bab = affine;
            crown.affine_bab_steps = crown.affine_bab_bisections = crown.affine_bab_polyak = 0;
            std::vector<NnVerifyGuide> steps;
            priv_trace_guides(&steps);
            nn.verify(p, 1e6, crown);
            priv_trace_guides(nullptr);
            // the margin at each of the oracle's bounds
            const lean::NnCrownBabRun run = lean::verify_crown_bab(nn, p, crown, &steps);
            for (const NnVerifyGuide &search : run.searches) {
                std::vector<double> bounds = search.root;
                for (const std::vector<double> &node : search.bounds) {
                    bounds.insert(bounds.end(), node.begin(), node.end());
                }
                at_bounds(bounds, crown, [&](const NnVerifyOptions &o) {
                    aux_check_crown_run(affine ? "affine-bab at a margin of a node"
                                               : "crown-bab at a margin of a node",
                                        nn, p, o, seen);
                });
            }
        }
    }
    test::check(margins > 100, std::to_string(margins) + " margins at a bound");
}

/// crown-bab at the margin of its root on wide sets, where the root's bound is above the
/// zonotope's: the search starts there, and the root does not verify at its own bound.
void aux_check_root_margin(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    std::map<std::string, int> searched;
    int together = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.9);
        NnProperty p = aux_property(rnd, 3, 3, 1, 0.8, 1, 0.0);
        p.b = p.b.full_like(p.b.shape(), aux_least(rnd, nn, p) - 6.0);
        NnVerifyOptions o = aux_options();
        o.refinement_method = "crown-bab";
        o.falsification_method = "center";
        o.crown_bab_steps = o.crown_bab_root_steps = o.crown_bab_witnesses = 0;
        o.crown_bab_batch = 4;
        // two polytopes, their roots at once: at the least bound one stays open, just below it none
        NnProperty two = p;
        two.poly_case = {0, 0};
        two.A = Tensor::concat({p.A, p.A}, 0);
        two.b = Tensor::concat({p.b, p.b - 0.25}, 0);
        o.verified_margin = 1e3;
        std::vector<NnVerifyGuide> guides;
        priv_trace_guides(&guides);
        nn.verify(two, 1e6, o);
        priv_trace_guides(nullptr);
        const std::vector<double> roots = guides.empty() ? std::vector<double>() : guides[0].root;
        if (roots.size() == 2 && roots[0] > 0) {
            for (const double margin : {roots[0], std::nextafter(roots[0], 0.0)}) {
                o.verified_margin = margin;
                const NnVerifyResult r =
                    aux_check_crown_run("two roots at the margin", nn, two, o, seen);
                const auto at = r.stats.find("crown_bab_roots_verified");
                // the zonotope or the roots exclude the second one
                together += at != r.stats.end() && at->second == 2 ? 1 : 0;
            }
        }
        // one polytope, by each search
        for (const std::string method : {"crown_bab", "affine_bab"}) {
            o.affine_bab = method == "affine_bab";
            o.verified_margin = 1e3;
            // the root's bound, where nothing is verified
            const NnVerifyResult open = nn.verify(p, 1e6, o);
            const auto root = open.stats.find(method + "_root_margin");
            if (root == open.stats.end() || root->second <= 0) {
                continue;
            }
            // the search at that margin, and just below it
            for (const double margin : {root->second, std::nextafter(root->second, 0.0)}) {
                o.verified_margin = margin;
                const NnVerifyResult r =
                    aux_check_crown_run(method + " at the margin of its root", nn, p, o, seen);
                const auto at = r.stats.find(method + "_root_margin");
                searched[method] += at != r.stats.end() && at->second == root->second ? 1 : 0;
            }
        }
    }
    test::check(together >= 5, std::to_string(together) + " roots of two polytopes at a margin");
    for (const std::string method : {"crown_bab", "affine_bab"}) {
        test::check(searched[method] >= 10, std::to_string(searched[method]) + " searches of " +
                                                method + " at the margin of their root");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            test::run_case("the dual certificate", [&] { aux_check_dual(rnd); });
            test::run_case("the margin", [&] { aux_check_margin(rnd); });
            test::run_case("the root's margin", [&] { aux_check_root_margin(rnd); });
        }
    });
    oracle::run("neuralNetwork.verifyReluBab", [](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            test::run_case("CROWN's bounds of the layers", [&] { aux_check_layers(rnd); });
        }
    });
    return test::finish("the optional bounds of verify's check against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

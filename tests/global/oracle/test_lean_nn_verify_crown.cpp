// test_lean_nn_verify_crown - verify with CROWN's bounds (VNN-COMP's) against CORALean
//
// NeuralNetwork::verify on dense ReLU chains against CORALean, bit for bit on lean, at the settings
// its proofs cover (dtype float64, fourier_motzkin_order "coralean", exact_backprop false, no steps
// in float32, no CROWN windows). The bounding "zonotope-alpha" with backward_bound and either
// alpha_method, and limited generators (num_init_gens, num_approx_err), against
// neuralNetwork.verifyZonotack: the verdict, the counterexample, every batch and the counts.
// refinement_method "crown-bab" with and without affine_bab against
// neuralNetwork.verifyCrownBab: the verdict, the counterexample, the open polytopes, the nodes and
// the least root margin. The long tier runs more margins.

// Authors:       Claude Opus 5.5
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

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

/// The options of the preset's check: CROWN's bound and the ascent of the slopes.
NnVerifyOptions aux_alpha_options(const std::string &method) {
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.backward_bound = true;
    o.alpha_method = method;
    o.alpha_iterations = 4;
    o.alpha_patience = 2;
    return o;
}

/// CORA.cpp's crown-bab in the oracle's scope; the branch and bound first, a cheap attack after it.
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
    return o;
}

/// The runs of the two verifiers with CROWN's bound in the check: rows of one polytope and of two,
/// several cases, both slope methods, margins around the least sampled row.
void aux_check_alpha(oracle::Random &rnd) {
    const NeuralNetwork small = aux_net(rnd, {2, 8, 8, 3}, 0.6);
    const NeuralNetwork deep = aux_net(rnd, {4, 12, 12, 12, 3}, 0.5);
    const NnProperty base = aux_property(rnd, 2, 3, 1, 0.25, 1, 0.0);
    const double least = aux_least_row(rnd, small, base);
    const NnProperty wide_box = aux_property(rnd, 4, 3, 1, 0.5, 1, 0.0);
    const double low = aux_least_row(rnd, deep, wide_box);
    const NnProperty two = aux_property(rnd, 4, 3, 2, 0.3, 2, 0.1);
    // the margins of the deeper net, more in the long tier
    std::vector<double> gaps = {0.01};
    if (test::long_tier()) {
        gaps.insert(gaps.end(), {-0.3, -0.05});
    }
    // per slope method: one polytope, a deeper net with and without the slopes, two cases
    for (const std::string method : {"crown", "zonotope"}) {
        for (const double gap : {-0.05, -0.004, 0.003}) {
            NnProperty p = base;
            p.b = p.b.full_like(p.b.shape(), least + gap);
            aux_check_run(method + " small " + std::to_string(gap), small, p,
                          aux_alpha_options(method));
        }
        for (const double gap : gaps) {
            NnProperty p = wide_box;
            p.b = p.b.full_like(p.b.shape(), low + gap);
            NnVerifyOptions o = aux_alpha_options(method);
            o.max_verif_iter = 16;
            aux_check_run(method + " deep " + std::to_string(gap), deep, p, o);
            // CROWN's bound alone, without the slopes' steps
            o.bounding_method = "conzonotope";
            aux_check_run(method + " deep backward " + std::to_string(gap), deep, p, o);
        }
        aux_check_run(method + " two cases", deep, two, aux_alpha_options(method));
    }
}

/// Limited input generators and error slots, in either order of the errors.
void aux_check_limited(oracle::Random &rnd) {
    const NeuralNetwork deep = aux_net(rnd, {4, 12, 12, 3}, 0.5);
    const NnProperty wide_box = aux_property(rnd, 4, 3, 1, 0.5, 1, 0.0);
    const double low = aux_least_row(rnd, deep, wide_box);
    const std::vector<std::pair<double, double>> limits = {
        {2, 3}, {4, 0}, {1, std::numeric_limits<double>::infinity()}, {3, 20}};
    // no error slots, all, or a few, for either order of the errors, with and without CROWN
    for (const std::string order : {"sensitivity*length", "length"}) {
        for (const auto &[gens, errors] : limits) {
            NnProperty p = wide_box;
            p.b = p.b.full_like(p.b.shape(), low - 0.05);
            NnVerifyOptions o = aux_alpha_options("crown");
            o.input_split_heuristic = "zono-norm-gradient";
            o.input_generator_heuristic = "zono-norm-gradient";
            o.approx_error_order = order;
            o.num_init_gens = gens;
            o.num_approx_err = errors;
            o.max_verif_iter = 10;
            const std::string what =
                order + " " + std::to_string(gens) + " " + std::to_string(errors);
            aux_check_run(what, deep, p, o);
            o.bounding_method = "conzonotope";
            o.backward_bound = false;
            aux_check_run(what + " zonotope", deep, p, o);
        }
    }
}

/// CORA.cpp's verify at "crown-bab" against the oracle's: the verdict, the point, the counts. An
/// oracle's "unknown" leaves the closing attack, which the oracle does not run.
void aux_check_crown_run(const std::string &what, const NeuralNetwork &nn, const NnProperty &p,
                         const NnVerifyOptions &o, std::map<std::string, int> &seen) {
    const NnVerifyResult mine = nn.verify(p, 1e6, o);
    const lean::NnCrownBabRun theirs = lean::verify_crown_bab(nn, p, o);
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

/// crown-bab and affine-bab: polytopes of one and two rows, limited root slots, both slopes of the
/// affine forms, CROWN's layer bounds on and off.
void aux_check_crown(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork deep = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    const NnProperty box = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
    const double low = aux_least_row(rnd, deep, box);
    std::vector<double> gaps = {-0.2};
    if (test::long_tier()) {
        gaps.insert(gaps.end(), {-0.02, -0.002, 0.01});
    }
    // margins around the least sampled row: proofs, open searches, each at five settings
    for (const double gap : gaps) {
        // the settings: crown-bab, affine-bab with either slopes, zonotope bounds, few generators
        NnProperty p = box;
        p.b = p.b.full_like(p.b.shape(), low + gap);
        const std::string at = "gap " + std::to_string(gap);
        NnVerifyOptions o = aux_crown_options();
        aux_check_crown_run(at, deep, p, o, seen);
        o.affine_bab = true;
        aux_check_crown_run(at + " affine", deep, p, o, seen);
        o.affine_bab_slopes = "chord";
        o.affine_bab_batch = 4;
        o.affine_bab_polyak = 0;
        aux_check_crown_run(at + " chord", deep, p, o, seen);
        o = aux_crown_options();
        o.relu_bab_crown_rounds = 0;
        aux_check_crown_run(at + " zonotope bounds", deep, p, o, seen);
        o = aux_crown_options();
        o.num_init_gens = 1;
        o.relu_bab_init_gens = 2;
        o.input_generator_heuristic = o.input_split_heuristic = "zono-norm-gradient";
        aux_check_crown_run(at + " few generators", deep, p, o, seen);
    }
    // two cases of two rows each
    for (const double offset : {-0.5, 0.2, 4.0}) {
        const NnProperty p = aux_property(rnd, 3, 3, 2, 0.3, 2, offset);
        NnVerifyOptions o = aux_crown_options();
        o.affine_bab = true;
        aux_check_crown_run("two rows " + std::to_string(offset), deep, p, o, seen);
    }
    // the runs cover a proof and a counterexample
    test::check(seen["unsat"] > 0 && seen["sat"] > 0, "crown-bab: a proof and a counterexample");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_alpha(rnd);
            aux_check_limited(rnd);
        }
    });
    oracle::run("neuralNetwork.verifyCrownBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_crown(rnd);
        }
    });
    return test::finish("verify with CROWN's bounds against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

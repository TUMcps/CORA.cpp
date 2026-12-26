// test_lean_nn_verify_crown - verify with CROWN's bounds (VNN-COMP's) against CORALean
//
// NeuralNetwork::verify on dense ReLU chains against CORALean, bit for bit on lean, at the settings
// its proofs cover (dtype float64, fourier_motzkin_order "coralean", exact_backprop false, no steps
// in float32, no CROWN windows). The bounding "zonotope-alpha" with backward_bound and either
// alpha_method, and limited generators (num_init_gens, num_approx_err), against
// neuralNetwork.verifyZonotack: the verdict, the counterexample, every batch with the bounds after
// each step on the slopes, and the counts.
// refinement_method "crown-bab" with and without affine_bab against
// neuralNetwork.verifyCrownBab: the verdict, the counterexample, the open polytopes, and the bounds
// of the layers' inputs (those of the zonotope at CROWN's bounds only through the polytopes it
// leaves open: the oracle does not return them), of the roots and of every node; also where the
// verdict rests on the second interval or on a polytope within the margin. The long tier runs more
// margins.

// Authors:       Claude Opus 5.5
// Written:       22-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/crown_bab
// ORACLE: coracpp/neuralNetwork/verify_bounding
// ORACLE: coracpp/neuralNetwork/verify_loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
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

/// One interval with two polytopes: the roots of the open ones' rows are bounded at once.
void aux_check_polytopes(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork deep = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    for (const int64_t K : {1, 2}) {
        // the second polytope of another offset, both of the first case
        NnProperty p = aux_property(rnd, 3, 3, 2, 0.5, K, 0.0);
        const double low = aux_least_row(rnd, deep, p);
        p.lo = p.lo.slice(0, 0, 1);
        p.hi = p.hi.slice(0, 0, 1);
        p.poly_case = {0, 0};
        for (const double gap : {-1.5, -0.3}) {
            p.b = Tensor::concat(
                {p.b.full_like({1, K}, low + gap), p.b.full_like({1, K}, low + 0.9 * gap)}, 0);
            NnVerifyOptions o = aux_crown_options();
            o.affine_bab = true;
            aux_check_crown_run("polytopes " + std::to_string(K) + " " + std::to_string(gap), deep,
                                p, o, seen);
        }
    }
}

/// affine-bab where a neuron's side is empty by less than its slack (kEmptySide): the second
/// layer's z = relu(x2) + relu(-x2) + 5e-7 is at least 5e-7 on its affine form, but below 0 on the
/// bounds of the zonotope, which has no generator of x2. The node of z <= 0 stays then.
void aux_check_empty_side() {
    const std::vector<Layer> layers = {
        {Tensor({{0, 1}, {0, -1}, {1, 0}}), Tensor({0, 0, 0})},
        {Tensor({{1, 1, 0}, {0, 0, 1}}), Tensor({5e-7, 0.5})},
        {Tensor({{1, 0.5}}), Tensor({0})},
    };
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers,
                           {Activation::relu, Activation::relu, Activation::identity});
    NnProperty p;
    p.lo = Tensor({{-2, -1}});
    p.hi = Tensor({{2, 1}});
    p.poly_case = {0};
    p.A = Tensor({1.0}).reshape({1, 1, 1});
    p.b = Tensor({{0.2}});
    // the zonotope's bounds, the chords, every node evaluated; one generator, of x1
    NnVerifyOptions o = aux_crown_options();
    o.relu_bab_crown_rounds = 0;
    o.affine_bab = true;
    o.affine_bab_slopes = "chord";
    o.affine_bab_polyak = 0;
    o.num_init_gens = o.relu_bab_init_gens = 1;
    std::map<std::string, int> seen;
    aux_check_crown_run("empty side", nn, p, o, seen);
}

/// Verdicts that rest on one interval or one polytope alone: the second case has the
/// counterexample, or a polytope between the others stays open by less than the margin.
void aux_check_verdicts(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork deep = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    // two cases of one polytope each: the first holds by 0.4, the second fails
    NnProperty two = aux_property(rnd, 3, 3, 2, 0.3, 1, 0.0);
    std::vector<double> least;
    least.reserve(2);
    for (int64_t k = 0; k < 2; ++k) {
        NnProperty one = two;
        one.lo = two.lo.slice(0, k, k + 1);
        one.hi = two.hi.slice(0, k, k + 1);
        one.A = two.A.slice(0, k, k + 1);
        least.push_back(aux_least_row(rnd, deep, one));
    }
    two.b = Tensor::from_data({least[0] - 0.4, least[1] + 0.15}, {2, 1});
    for (const bool affine : {false, true}) {
        NnVerifyOptions o = aux_crown_options();
        o.affine_bab = affine;
        aux_check_crown_run("the second case fails", deep, two, o, seen);
    }
    test::check(seen["sat"] == 2, "the second case has a counterexample");
    // of three polytopes two hold by more than the margin 0.3, one by less: open by it alone
    const NeuralNetwork small = aux_net(rnd, {2, 4, 3, 3}, 0.8);
    for (const bool wide : {false, true}) { // wide: the roots leave several open
        NnProperty three = aux_property(rnd, 2, 3, 1, wide ? 0.5 : 0.1, 1, 0.0);
        three.A = Tensor({{1, -1, 0}, {-1, 0, 1}, {0, 1, 0.5}}).reshape({3, 1, 3});
        three.poly_case = {0, 0, 0};
        const double within = wide ? 0.1 : 0.28, beyond = wide ? 0.5 : 0.35;
        std::vector<double> low;
        low.reserve(3);
        for (int64_t k = 0; k < 3; ++k) {
            NnProperty one = three;
            one.A = three.A.slice(0, k, k + 1);
            low.push_back(aux_least_row(rnd, small, one));
        }
        for (const std::size_t open : {0, 1, 2, 3}) { // 3: all of them
            std::vector<double> b;
            b.reserve(3);
            for (std::size_t k = 0; k < 3; ++k) {
                b.push_back(low[k] - (k == open || open == 3 ? within : beyond));
            }
            three.b = Tensor::from_data(b, {3, 1});
            for (const bool affine : {false, true}) {
                NnVerifyOptions o = aux_crown_options();
                o.affine_bab = affine;
                o.verified_margin = 0.3;
                aux_check_crown_run((wide ? "wide, polytope " : "polytope ") +
                                        std::to_string(open) + " within the margin",
                                    small, three, o, seen);
            }
        }
    }
    test::check(seen["unknown"] == 16, "a polytope within the margin stays open");
}

/// The number of the crown searches' slopes, and of those that are no binary32 number.
std::pair<int, int> aux_slopes(const std::vector<NnVerifyGuide> &guides) {
    int all = 0, wide = 0;
    for (const NnVerifyGuide &g : guides) {
        for (const auto &node : g.alpha) {
            for (const auto &row : node) {
                for (const std::vector<double> &layer : row) {
                    for (const double a : layer) {
                        ++all;
                        wide += double(float(a)) != a ? 1 : 0;
                    }
                }
            }
        }
    }
    return {all, wide};
}

/// Which number type the steps on the slopes run in, with the search dtype float32: float64 as the
/// oracle's, or with crown_bab_search binary32, whose steps the oracle does not take. Not on lean,
/// which has no float32.
void aux_check_search_dtype(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.02);
    for (const bool search : {false, true}) {
        NnVerifyOptions o = aux_crown_options();
        o.dtype = DType::float32;
        o.crown_bab_search = search;
        // the slopes at which the nodes are bounded
        std::vector<NnVerifyGuide> guides;
        priv_trace_guides(&guides);
        nn.verify(p, 1e6, o);
        priv_trace_guides(nullptr);
        const auto [all, wide] = aux_slopes(guides);
        test::check(all > 100, "the search has slopes");
        if (search) {
            // the check has no oracle number
            test::check(wide == 0, "crown_bab_search: every slope is a binary32 number");
        } else {
            test::check(wide > 0, "without crown_bab_search the steps run in float64");
            aux_check_own_roots("steps in float64", guides,
                                lean::verify_crown_bab(nn, p, o, nullptr, int64_t(1) << 30));
        }
    }
}

/// The search's copy of a network's maps of its residuals in the search's dtype (a dtype has no
/// oracle number), and the search on it with every node's bound the oracle's.
void aux_check_copies(oracle::Random &rnd) {
    std::vector<Layer> layers = {{rnd.matrix(3, 3), rnd.point(3)},
                                 {rnd.matrix(3, 3), rnd.point(3)}};
    layers[1].residuals = {{-1, std::make_shared<const Layer>(Layer{rnd.matrix(3, 3), Tensor()})}};
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers,
                           {Activation::relu, Activation::identity});
    const ZonoNet net(nn, 1, 1, "singh", "length"), copy = priv_zono_net_to(net, DType::float32);
    int maps = 0;
    for (const std::vector<Residual> &residuals : copy.residuals) {
        for (const Residual &residual : residuals) {
            ++maps;
            test::check(residual.map->dense().dtype() == DType::float32,
                        "a residual's map in the search's dtype");
        }
    }
    test::check(maps == 1, "the copy keeps the residual");
    // a search of this network with its steps in binary32
    NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.5);
    NnVerifyOptions o = aux_crown_options();
    o.dtype = DType::float32;
    o.crown_bab_search = true;
    o.verified_margin = 1e3; // no bound closes a node
    aux_check_guided_run("the copies", nn, p, o);
}

/// The copies of bounds in the search's dtype, before any search reads them (a dtype has no oracle
/// number; the searches behind compare their bounds).
void aux_check_bounds_copy() {
    const ZonoBounds bounds{{Tensor({{-1.0, -0.5}})}, {Tensor({{1.0, 0.25}})}};
    const ZonoBounds narrow = priv_bounds_to(bounds, DType::float32);
    test::check(narrow.l[0].dtype() == DType::float32 && narrow.u[0].dtype() == DType::float32,
                "the bounds in the search's dtype");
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
            aux_check_polytopes(rnd);
            aux_check_empty_side();
        } else {
            aux_check_bounds_copy();
            aux_check_search_dtype(rnd);
            aux_check_copies(rnd);
        }
    });
    // a run of its own: its numbers do not move those of the cases above
    oracle::run("neuralNetwork.verifyCrownBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_verdicts(rnd);
        }
    });
    return test::finish("verify with CROWN's bounds against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

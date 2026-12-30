// test_lean_nn_verify_relu - verify's relu-bab (the ReLU splits on a frozen zonotope) vs CORALean
//
// NeuralNetwork::verify at refinement_method "relu-bab" against neuralNetwork.verifyReluBab, bit
// for bit on lean: the verdict, the bounds of the layers' inputs, the open polytopes, the searches
// and the bound of every node. The order of the splits, the slopes of the chords and the
// multipliers go to the oracle: CORALean's theorem holds for any. Polytopes of one and two rows,
// one and two of an interval, two intervals, limited input generators (the rest in the interval
// center's radius), either order of the splits, few and no faces, the root with and without CROWN's
// bounds and its backward bound. The table of the splits holds every neuron that crosses zero, with
// chords that are steep enough. Convolutions with a residual, an earlier layer's output or no ReLU
// between them, with CROWN's windows asked for, as they are.
//
// Not compared: a node's rows below its best one, and a counterexample that CORA.cpp's witnesses
// find on the way (the oracle has none; each is checked on the network). Polytopes of one, two and
// three rows in one property: the rows that fill up the shorter ones do not go to the oracle.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/verify_relu_bab

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h" // IWYU pragma: keep (Conv2d, a use that the tool misses)
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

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

/// CORA.cpp's relu-bab in the oracle's scope; the branch and bound first, a cheap attack after it.
NnVerifyOptions aux_relu_options() {
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.backward_bound = true;
    o.refinement_method = "relu-bab";
    o.falsification_method = "center";
    o.relu_bab_crown_iterations = 3;
    o.relu_bab_dual_steps = 6;
    o.relu_bab_root_steps = 12;
    o.relu_bab_faces = 4;
    o.relu_bab_witnesses = 0;
    return o;
}

/// The settings of the runs by their names.
std::vector<std::pair<std::string, NnVerifyOptions>> aux_settings() {
    std::vector<std::pair<std::string, NnVerifyOptions>> all;
    const auto add = [&](const std::string &name, auto change) {
        NnVerifyOptions o = aux_relu_options();
        change(o);
        all.emplace_back(name, o);
    };
    add("faces", [](NnVerifyOptions &) {});
    add("by the errors", [](NnVerifyOptions &o) { o.relu_bab_order = "error"; });
    add("no faces", [](NnVerifyOptions &o) { o.relu_bab_faces = 0; });
    add("no backward bound", [](NnVerifyOptions &o) { o.backward_bound = false; });
    add("zonotope bounds", [](NnVerifyOptions &o) {
        o.relu_bab_crown_rounds = 0;
        o.backward_bound = false;
    });
    add("zonotope bounds, backward bound", [](NnVerifyOptions &o) { o.relu_bab_crown_rounds = 0; });
    // the children at their parents' multipliers, which the bound without any may beat
    add("no steps", [](NnVerifyOptions &o) {
        o.relu_bab_faces = 8;
        o.relu_bab_dual_steps = 0;
    });
    // one input generator: the other inputs stay in the center's radius
    add("few generators", [](NnVerifyOptions &o) {
        o.num_init_gens = 1;
        o.relu_bab_init_gens = 2;
        o.input_generator_heuristic = o.input_split_heuristic = "zono-norm-gradient";
    });
    return all;
}

/// One polytope of one row, margins around the least sampled row, at every setting.
void aux_check_settings(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork deep = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    const NnProperty box = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
    const double low = aux_least_row(rnd, deep, box);
    std::vector<double> gaps = {-0.9, -0.4};
    if (test::long_tier()) {
        gaps.insert(gaps.end(), {-0.7, -0.2, -0.02, 0.01});
    }
    for (const double gap : gaps) {
        NnProperty p = box;
        p.b = p.b.full_like(p.b.shape(), low + gap);
        for (const auto &[name, o] : aux_settings()) {
            aux_check_relu_run(name + " " + std::to_string(gap), deep, p, o, seen);
        }
    }
    // the searches prove some and split to the last neuron on others
    test::check(seen["unsat"] > 0 && seen["unknown"] > 0, "relu-bab: proofs and open searches");
}

/// Networks and margins at which the root decides, barely does not, or splits a few neurons.
void aux_check_margins(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const auto settings = aux_settings();
    for (int net = 0; net < 6; ++net) {
        const NeuralNetwork deep = aux_net(rnd, {3, 5, 5, 3}, 0.8);
        NnProperty p = aux_property(rnd, 3, 3, 1, 0.3, 1, 0.0);
        const double low = aux_least_row(rnd, deep, p);
        for (int i = 0; i < 8; ++i) {
            p.b = p.b.full_like(p.b.shape(), low - 0.05 * (i + 1));
            const auto &[name, o] = settings[std::size_t(net + i) % settings.size()];
            aux_check_relu_run("net " + std::to_string(net) + ", " + name + " " + std::to_string(i),
                               deep, p, o, seen);
        }
    }
    test::check(seen["unsat"] > 0, "relu-bab at the root's margins: proofs");
}

/// Two intervals of two rows each, and one interval with two polytopes of one and of two rows.
void aux_check_polytopes(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork deep = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    for (const double offset : {-0.5, 0.2, 4.0}) {
        const NnProperty p = aux_property(rnd, 3, 3, 2, 0.3, 2, offset);
        aux_check_relu_run("two intervals " + std::to_string(offset), deep, p, aux_relu_options(),
                           seen);
    }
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
            aux_check_relu_run("polytopes " + std::to_string(K) + " " + std::to_string(gap), deep,
                               p, aux_relu_options(), seen);
        }
    }
    test::check(seen["unsat"] > 0, "relu-bab on several polytopes: a proof");
}

/// Polytopes of different numbers of rows in one property, the shorter ones filled up with rows of
/// an infinite b, before, between and after the others: only the real rows go to the oracle.
void aux_check_mixes(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork deep = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    const double none = std::numeric_limits<double>::infinity();
    for (const bool one_interval : {true, false}) {
        NnProperty p = aux_property(rnd, 3, 3, 3, 0.4, 3, 0.0);
        const double low = aux_least_row(rnd, deep, p);
        if (one_interval) {
            p.lo = p.lo.slice(0, 0, 1);
            p.hi = p.hi.slice(0, 0, 1);
            p.poly_case = {0, 0, 0};
        }
        for (const double gap : {-1.5, -0.3, -0.03}) {
            // one row, three rows, two rows
            const double a = low + gap, b = low + 0.9 * gap;
            p.b = Tensor::like(p.b, {a, none, none, b, b, a, none, a, b}, {3, 3});
            for (const int64_t faces : {0, 4}) {
                NnVerifyOptions o = aux_relu_options();
                o.relu_bab_faces = faces;
                aux_check_relu_run("rows 1, 3, 2, " +
                                       std::string(one_interval ? "one interval" : "three") + " " +
                                       std::to_string(gap) + " faces " + std::to_string(faces),
                                   deep, p, o, seen);
            }
        }
    }
    test::check(seen["unsat"] > 0 && seen["unknown"] > 0,
                "relu-bab on a mix of rows: both answers");
}

/// Convolutions with CROWN's windows asked for, against the oracle's run on the network as it is:
/// a chain has windows, the others do not. The property holds by far, so the runs are short.
void aux_check_windows(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    // convolutions that keep the image's size
    const auto layers = [&] {
        std::vector<Layer> list;
        list.reserve(4);
        for (int k = 0; k < 4; ++k) {
            list.push_back(Conv2d(rnd.matrix(1, 9).reshape({1, 1, 3, 3}) * 0.4, rnd.point(9) * 0.1,
                                  {1, 3, 3}, {{1, 1}, {1, 1}, {1, 1, 1, 1}, 1}));
        }
        return list;
    };
    const auto run = [&](const std::string &what, const std::vector<Layer> &list,
                         Activation first) {
        const NeuralNetwork nn(cora::nn::detail::Pairs{}, list,
                               {first, Activation::relu, Activation::relu, Activation::identity});
        NnProperty p = aux_property(rnd, 9, 9, 1, 0.5, 1, 0.0);
        p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 4.0);
        // the layers' bounds are what is compared
        NnVerifyOptions o = aux_relu_options();
        o.relu_bab_crown_iterations = 2;
        o.relu_bab_crown_windows = true;
        aux_check_relu_run("windows, " + what, nn, p, o, seen);
    };
    // the chain, then one change each
    run("a chain", layers(), Activation::relu);
    run("no ReLU between", layers(), Activation::identity);
    std::vector<Layer> list = layers();
    list[1].residuals = {{-1, nullptr}};
    run("a residual", list, Activation::relu);
    list = layers();
    list[2].source = 0;
    list[3].residuals = {{1, nullptr}}; // the last layer reads the second
    run("an earlier layer's output", list, Activation::relu);
}

/// The table of the splits: every neuron whose input crosses zero, however little, and chords at
/// least as steep as u / (u - l), which holds at any slope from there on.
void aux_check_table(oracle::Random &rnd) {
    const double inf = std::numeric_limits<double>::infinity();
    for (int trial = 0; trial < 5; ++trial) {
        const NeuralNetwork nn = aux_net(rnd, {4, 20, 20, 3}, 0.6);
        const ZonoNet net(nn, inf, inf, "bounds", "length");
        const Tensor x = rnd.matrix(1, 4) * 0.5, r = rnd.matrix(1, 4).abs() * 0.5;
        const ZonoInput in = net.input_zonotope(x, r);
        const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
        // the table, and the ids of the neurons that cross zero
        const PrivSplitTable table = priv_split_table(out, net);
        std::vector<double> ids;
        for (const ZonoLayerRecord &rec : out.layers) {
            const std::vector<double> l = rec.l.data(), u = rec.u.data();
            for (std::size_t k = 0; k < l.size(); ++k) {
                if (l[k] < 0.0 && u[k] > 0.0) {
                    ids.push_back(double(rec.first_id) + double(k));
                }
            }
        }
        test::check(!ids.empty() && table.ids.data() == ids,
                    "the table holds every neuron that crosses zero");
        const std::vector<double> l = table.l.data(), u = table.u.data(),
                                  slope = priv_chord_slopes(table.l, table.u).data();
        bool steep = true;
        for (std::size_t k = 0; k < l.size(); ++k) {
            // the product within 2^-64 of the exact one
            const long double width = static_cast<long double>(u[k]) - l[k];
            steep = steep && static_cast<long double>(slope[k]) * width >= u[k];
        }
        test::check(steep, "a chord is at least as steep as u / (u - l)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyReluBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_settings(rnd);
            aux_check_margins(rnd);
            aux_check_polytopes(rnd);
            aux_check_mixes(rnd);
            aux_check_windows(rnd);
            aux_check_table(rnd);
        }
    });
    return test::finish("relu-bab against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

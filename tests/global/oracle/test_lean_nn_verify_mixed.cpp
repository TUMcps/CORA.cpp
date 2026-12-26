// test_lean_nn_verify_mixed - the root of crown-bab behind products and softmaxes against CORALean
//
// CORALean's neuralNetwork.verifyCrownBab takes ReLU chains only; here the root of CORA.cpp's
// crown-bab runs on chains with a product or a softmax between ReLUs. Bit for bit on lean: the
// bounds of the ReLUs' inputs against neuralNetwork.crownBounds, at the zonotope that keeps a slot
// for every error of the other layers, and the root's bound of every row after its steps on the
// slopes against neuralNetwork.backwardBound at those bounds. The splits are the crossing neurons
// of the ReLUs alone. With the products' planes the bounds of the layers' inputs are the oracle's
// with steps on the planes; without the time for them those by the set's line.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/crown_bab
// ORACLE: coracpp/neuralNetwork/crown_bounds

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora::nn;

using cora::Json;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kStart = 0.25; ///< the mix that the products' planes start at

/// A chain of `kinds`, a letter per layer: r ReLU, p product, s softmax (two layers); then a linear
/// layer with two outputs.
NeuralNetwork aux_chain(oracle::Random &rnd, const std::string &kinds) {
    std::vector<Layer> layers;
    std::vector<Activation> act;
    int64_t n = 3;
    const auto add = [&](const Tensor &W, const Tensor &b, Activation a) {
        layers.push_back({W, b});
        act.push_back(a);
        n = W.shape()[0];
    };
    for (const char kind : kinds) {
        if (kind == 'r') {
            add(rnd.matrix(5, n) * 0.8, rnd.point(5) * 0.1, Activation::relu);
        } else if (kind == 'p') {
            add(rnd.matrix(4, n) * 0.6, rnd.point(4) * 0.3, Activation::product);
        } else {
            // the exponentials, then the reciprocals of their sums
            add(rnd.matrix(4, n) * 0.5, rnd.point(4) * 0.2, Activation::exp);
            add(rnd.matrix(3, 4).abs(), rnd.point(3).abs() + 0.5, Activation::reciprocal);
        }
    }
    add(rnd.matrix(2, n), rnd.point(2) * 0.1, Activation::identity);
    return {cora::nn::detail::Pairs{}, layers, act};
}

/// crown-bab with CROWN's bounds of the layers' inputs; the search of the nodes stays short.
NnVerifyOptions aux_mixed_options(bool lse) {
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.backward_bound = true;
    o.refinement_method = "crown-bab";
    o.falsification_method = "center";
    o.relu_bab_crown_iterations = 3;
    o.crown_bab_steps = 1;
    o.crown_bab_root_steps = 6;
    o.crown_bab_batch = 8;
    o.crown_softmax_lse = lse;
    o.crown_product_start = kStart;
    return o;
}


// The oracle's request ----------------------------------------------------------------------------

/// The root's net at its slots: those of the ReLUs' crossing neurons and every one of the others.
ZonoNet aux_root_net(const NeuralNetwork &nn, const Tensor &x, const Tensor &r) {
    ZonoNet net(nn, kInf, kInf, "singh", "length");
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    for (const ZonoLayerRecord &rec : out.layers) {
        const auto k = std::size_t(rec.index);
        if (net.activations[k] == Activation::relu) {
            const auto crossing = int64_t((priv_crossing(rec.l, rec.u) + 0.0).sum().item());
            net.q += crossing - net.slots[k];
            net.slots[k] = crossing;
        }
    }
    return net;
}

/// A matrix on the wire; a vector as a column.
Json aux_wire(const Tensor &T) {
    return lean::Tensor(T.shape().size() == 1 ? T.expand_dims(-1) : T).to_json();
}

/// The layers at the record, their bounds those of `cut` where it has them; with lse a softmax is
/// one layer with the upper line.
Json aux_layers(const NeuralNetwork &nn, const ZonoPropagation &out, const ZonoBounds *cut,
                bool lse) {
    const std::vector<Activation> &act = nn.pairs().activations;
    const auto linear = [&](Json layer, std::size_t k) {
        const Layer &map = nn.pairs().layers[k];
        return layer.set("W", aux_wire(map.W)).set("b", aux_wire(map.b));
    };
    const auto bound = [&](std::size_t k, bool upper) {
        const Tensor &own = upper ? out.layers[k].u : out.layers[k].l;
        return aux_wire((cut ? (upper ? cut->u[k] : cut->l[k]) : own).squeeze(0));
    };
    Json layers = Json::array();
    for (std::size_t k = 0; k < act.size(); ++k) {
        layers.push(linear(Json::object().set("kind", "linear"), k));
        if (act[k] == Activation::identity) {
            continue;
        }
        const ZonoLayerRecord &rec = out.layers[k];
        Json layer = Json::object().set("l", bound(k, false)).set("u", bound(k, true));
        // the depths of the roots, exp and log are unused at nearest
        if (act[k] == Activation::relu) {
            layer.set("kind", "relu");
        } else if (act[k] == Activation::reciprocal) {
            layer.set("kind", "reciprocal").set("p", int64_t(60));
        } else if (act[k] == Activation::product) {
            const lean::Zonotope Z(rec.c_in.matrix_transpose(),
                                   rec.G_in.squeeze(0).matrix_transpose());
            layer.set("kind", "product").set("Z", Z.to_json()).set("p", int64_t(60));
            if (rec.dr_in.defined()) {
                layer.set("dr", aux_wire(rec.dr_in.squeeze(0)));
            }
        } else {
            layer.set("kind", "exp").set("k", int64_t(30)).set("p", int64_t(60));
            if (lse) {
                // the sums are the next layer
                ++k;
                layer = linear(layer.set("kind", "softmax"), k)
                            .set("sum_l", bound(k, false))
                            .set("sum_u", bound(k, true));
            }
        }
        layers.push(layer);
    }
    return layers;
}

/// The request over the interval (x, r) with `steps` steps of Adam of size `step`.
std::vector<lean::Operand> aux_request(const Json &layers, const Tensor &x, const Tensor &r,
                                       int64_t steps, double step) {
    const std::string dtype = lean::Tensor(x).dtype();
    std::vector<lean::Operand> args{{"layers", lean::Wire(layers, dtype)},
                                    {"x", lean::Wire(aux_wire(x.squeeze(0)), dtype)},
                                    {"r", lean::Wire(aux_wire(r.squeeze(0)), dtype)}};
    if (steps == 0) {
        return args;
    }
    // the powers of Adam's constants from the first on
    std::vector<double> p1, p2;
    for (int64_t t = 1; t <= steps; ++t) {
        p1.push_back(std::pow(0.9, double(t)));
        p2.push_back(std::pow(0.999, double(t)));
    }
    args.insert(args.end(), {{"steps", steps},
                             {"step", step},
                             {"beta1_pow", lean::Tensor(Tensor::from_data(p1, {steps, 1}))},
                             {"beta2_pow", lean::Tensor(Tensor::from_data(p2, {steps, 1}))},
                             {"adam_floor", cora::numerics::kAdamEpsilon}});
    return args;
}

/// The oracle's bounds of every activation layer's input at the record; with `planes` the products'
/// planes take steps too.
ZonoBounds aux_lean_bounds(const NeuralNetwork &nn, const ZonoPropagation &out, const Tensor &x,
                           const Tensor &r, const NnVerifyOptions &o, bool planes) {
    std::vector<lean::Operand> args = aux_request(
        aux_layers(nn, out, nullptr, o.crown_softmax_lse), x, r,
        planes ? o.crown_product_iterations : o.relu_bab_crown_iterations, o.relu_bab_crown_step);
    if (planes) {
        args.push_back({"product_start", kStart});
    }
    ZonoBounds bounds;
    for (const lean::Reply &layer : lean::ask("neuralNetwork.crownBounds", args).list("layers")) {
        const Tensor l = layer.get<lean::Tensor>("l").gather();
        const Tensor u = layer.get<lean::Tensor>("u").gather();
        bounds.l.push_back(l.reshape({1, l.numel()}));
        bounds.u.push_back(u.reshape({1, u.numel()}));
    }
    // the last layer has no activation
    bounds.l.emplace_back();
    bounds.u.emplace_back();
    return bounds;
}


// The root ----------------------------------------------------------------------------------------

/// Of a result's statistics the number of the name, 0 if it is not there.
double aux_stat(const NnVerifyResult &r, const std::string &name) {
    const auto it = r.stats.find(name);
    return it == r.stats.end() ? 0.0 : it->second;
}

/// The bounds of the ReLUs' inputs of a run against the zonotope's and the oracle's; the number of
/// neurons that cross zero at the latter.
double aux_check_bounds(const std::string &what, const NeuralNetwork &nn,
                        const std::vector<NnLayerBounds> &layers, const ZonoPropagation &out,
                        const ZonoBounds &bounds) {
    test::check(layers.size() == 1, what + ": the bounds of one interval");
    double crossing = 0;
    std::size_t relu = 0;
    for (std::size_t k = 0; k < out.layers.size(); ++k) {
        if (nn.pairs().activations[k] != Activation::relu) {
            continue;
        }
        const std::string at = what + ", layer " + std::to_string(k);
        const NnLayerBounds &mine = layers.at(0);
        // the zonotope before CROWN's round, then the bounds after it
        oracle::check(at + ": the zonotope's l", mine.zonotope_l.at(relu) + 0.0,
                      out.layers[k].l + 0.0);
        oracle::check(at + ": the zonotope's u", mine.zonotope_u.at(relu) + 0.0,
                      out.layers[k].u + 0.0);
        oracle::check(at + ": l", mine.l.at(relu) + 0.0, bounds.l[k] + 0.0);
        oracle::check(at + ": u", mine.u.at(relu) + 0.0, bounds.u[k] + 0.0);
        crossing += (priv_crossing(bounds.l[k], bounds.u[k]) + 0.0).sum().item();
        ++relu;
    }
    test::check(relu == layers.at(0).l.size(), what + ": the ReLU layers alone");
    return crossing;
}

/// The root of a chain at rows of K outputs that it leaves open; whether steps moved its bound.
bool aux_check_root(oracle::Random &rnd, const std::string &kinds, int64_t K, bool lse) {
    // 1. the run, the offsets zero: a bound is that of the row itself
    const NeuralNetwork nn = aux_chain(rnd, kinds);
    const NnProperty p = aux_property(rnd, 3, 2, 1, 0.5, K, 0.0);
    const NnVerifyOptions o = aux_mixed_options(lse);
    std::vector<NnVerifyGuide> guides;
    std::vector<NnLayerBounds> layers;
    priv_trace_guides(&guides);
    priv_trace_layer_bounds(&layers);
    const NnVerifyResult mine = nn.verify(p, 1e6, o);
    priv_trace_guides(nullptr);
    priv_trace_layer_bounds(nullptr);
    if (guides.empty()) {
        return false; // the center or the zonotope decided
    }
    // 2. the zonotope of the root, and the oracle's bounds of the layers' inputs at it
    const std::string what = kinds + (lse ? ", upper line, " : ", ") + std::to_string(K) + " rows";
    const Tensor x = (p.lo + p.hi) * 0.5, r = (p.hi - p.lo) * 0.5;
    const ZonoNet net = aux_root_net(nn, x, r);
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    const ZonoBounds bounds = aux_lean_bounds(nn, out, x, r, o, false);
    const double crossing = aux_check_bounds(what, nn, layers, out, bounds);
    test::check(aux_stat(mine, "crown_bab_crossing") == crossing,
                what + ": the splits are the ReLUs' crossing neurons");
    // 3. the root's rows by the oracle, on the zonotope at those bounds
    const ZonoPropagation cut =
        net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true, nullptr, &bounds);
    const Json at = aux_layers(nn, cut, &bounds, lse);
    const Tensor rows = p.A.reshape({K, 2});
    const auto lower = [&](int64_t steps) {
        std::vector<lean::Operand> args = aux_request(at, x, r, steps, o.crown_bab_alpha_step);
        args.push_back({"C", lean::Tensor(rows)});
        return lean::ask("neuralNetwork.backwardBound", args).get<lean::Tensor>("lower").gather();
    };
    // the steps end where one row alone proves the polytope
    const Tensor first = lower(0);
    Tensor best = first;
    for (int64_t t = 1; t <= o.crown_bab_root_steps && best.max().item() <= o.verified_margin;
         ++t) {
        best = lower(t);
    }
    const std::vector<double> root = guides[0].root;
    test::check(int64_t(root.size()) == K, what + ": a bound per row");
    oracle::check(what + ": the root", Tensor::like(best, root, best.shape()) + 0.0, best + 0.0);
    // 4. no box of this size is proved against a point of it
    test::check(mine.status != "unsat" || aux_least_row(rnd, nn, p) > 0 || K > 1,
                what + ": a proof holds at the sampled points");
    return best.greater(first).sum().item() > 0;
}


// The products' planes ----------------------------------------------------------------------------

/// The round for the products' planes: with its time share the oracle's bounds with steps on the
/// planes, without it those by the set's line and a count of the round left out.
void aux_check_planes(oracle::Random &rnd, const std::string &kinds, const NeuralNetwork &nn) {
    const NnProperty p = aux_property(rnd, 3, 2, 1, 0.5, 1, 0.0);
    const bool product = kinds.find('p') != std::string::npos;
    const Tensor x = (p.lo + p.hi) * 0.5, r = (p.hi - p.lo) * 0.5;
    const ZonoNet net = aux_root_net(nn, x, r);
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    for (const int64_t steps : {0, 2}) {
        for (const double share : {0.0, 1.0}) {
            NnVerifyOptions o = aux_mixed_options(false);
            o.crown_product_steps = steps;
            o.crown_product_max_share = share;
            o.crown_product_iterations = 5;
            std::vector<NnLayerBounds> layers;
            priv_trace_layer_bounds(&layers);
            const NnVerifyResult mine = nn.verify(p, 1e6, o);
            priv_trace_layer_bounds(nullptr);
            // the planes' round follows only where a step on them is asked for and has its time
            const bool planes = steps > 0 && share > 0;
            const std::string what =
                kinds + ", " + std::to_string(steps) + " steps, share " + std::to_string(share);
            aux_check_bounds(what, nn, layers, out, aux_lean_bounds(nn, out, x, r, o, planes));
            test::check(aux_stat(mine, "crown_product_planes") == (planes ? 1.0 : 0.0),
                        what + ": the planes in the statistics");
            const double left_out = product && steps > 0 && !planes ? 1.0 : 0.0;
            test::check(aux_stat(mine, "fallback_product_planes") == left_out,
                        what + ": the round left out in the statistics");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.backwardBound", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        for (const std::string kinds : {"rpr", "prr", "rsr", "srr"}) {
            int moved = 0;
            for (const int64_t K : {1, 1, 2, 2}) {
                for (const bool lse : {false, true}) {
                    test::run_case(kinds, [&] { moved += aux_check_root(rnd, kinds, K, lse); });
                }
            }
            test::check(moved > 0, kinds + ": the root's steps move its bound");
        }
    });
    oracle::run("neuralNetwork.crownBounds", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        for (int trial = 0; trial < 3; ++trial) {
            for (const std::string kinds : {"rpr", "prr"}) {
                test::run_case("planes of " + kinds,
                               [&] { aux_check_planes(rnd, kinds, aux_chain(rnd, kinds)); });
            }
            // without a product no round is left out
            test::run_case("planes of ReLUs",
                           [&] { aux_check_planes(rnd, "rr", aux_net(rnd, {3, 5, 5, 2}, 0.8)); });
        }
    });
    return test::finish("the root of crown-bab behind products and softmaxes against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_lean_nn_backward_patterns - CROWN's passes on every order of layers against CORALean
//
// Bit for bit on lean, on chains where a ReLU, a product, a softmax, an exponential and a layer
// without activation follow each other in every order, at the start, in the middle and as the last
// layers, for one and for several intervals at once: priv_backward_lower, priv_backward_alpha and
// each step on the slopes against neuralNetwork.backwardBound, priv_crown_bounds against
// neuralNetwork.crownBounds. Then the lists a pass reads per layer (slopes, bounds, signs,
// multipliers, planes): shorter than the layers or with an undefined entry, such a layer is passed
// as one that the oracle gets no entry of. The entries left out are still in memory, so that a
// read beyond the list changes the bound.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/slope_steps
// ORACLE: coracpp/neuralNetwork/backward_bounds
// ORACLE: coracpp/neuralNetwork/crown_bounds

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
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

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kStep = 0.25;             ///< Adam's step
constexpr double kStart = 0.25;            ///< the mix that the products' planes start at
constexpr int64_t kAll = int64_t(1) << 30; ///< a memory limit that no test reaches

/// The value with -0 as 0.
Tensor aux_zero(const Tensor &x) { return x + 0.0; }

/// A matrix on the wire; a vector as a column.
Json aux_wire(const Tensor &T) {
    return lean::Tensor(T.shape().size() == 1 ? T.expand_dims(-1) : T).to_json();
}


// The chains --------------------------------------------------------------------------------------

/// A chain, its record over the intervals (x, r) (B, n), and rows (R, m) on its output.
struct Chain {
    std::vector<Layer> layers;
    std::vector<Activation> act;
    ZonoNet net;
    Tensor x, r, rows;
    ZonoPropagation out;
};

/// The chain of the kinds, a letter per layer: r ReLU, p product, s softmax (two layers), e exp,
/// i no activation; every layer bounded loosely, by one error slot.
Chain aux_chain(oracle::Random &rnd, const std::string &kinds, int64_t sets, double radius = 0.8) {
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
        } else if (kind == 's') {
            // the exponentials, then the reciprocals of their sums
            add(rnd.matrix(4, n) * 0.5, rnd.point(4) * 0.2, Activation::exp);
            add(rnd.matrix(3, 4).abs(), rnd.point(3).abs() + 0.5, Activation::reciprocal);
        } else if (kind == 'e') {
            add(rnd.matrix(3, n) * 0.4, rnd.point(3) * 0.2, Activation::exp);
        } else {
            add(rnd.matrix(4, n) * 0.6, rnd.point(4) * 0.2, Activation::identity);
        }
    }
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, act);
    Chain c{layers, act, ZonoNet(nn, kInf, 1, "singh", "length"), {}, {}, {}, {}};
    c.x = rnd.matrix(sets, 3) * 0.5;
    c.r = rnd.matrix(sets, 3).abs() * radius + 0.1;
    c.rows = rnd.matrix(3, n);
    const ZonoInput in = c.net.input_zonotope(c.x, c.r);
    c.out = c.net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    return c;
}

/// Every order of two kinds: as the whole chain, behind a ReLU, before one, and between layers
/// without activation, several of them in a row.
std::vector<std::string> aux_orders() {
    std::vector<std::string> out;
    for (const char a : std::string("rpsei")) {
        for (const char b : std::string("rpsei")) {
            const std::string two{a, b};
            out.push_back(two);
            out.push_back("r" + two);
            out.push_back(two + "r");
            out.push_back("ii" + std::string{a} + "ii" + std::string{b} + "ii");
        }
    }
    return out;
}


// The oracle's request ----------------------------------------------------------------------------

/// What a pass reads of a layer beside the record, a tensor (n) per layer; undefined: nothing.
struct Entries {
    std::vector<Tensor> l, u;  ///< the bounds, else the record's
    std::vector<Tensor> alpha; ///< the ReLUs' lower slopes, else CROWN's
};

/// The layers of set j; with lse a softmax is one layer with the upper line, else two.
Json aux_layers(const Chain &c, int64_t j, bool lse, const Entries &given) {
    const auto entry = [](const std::vector<Tensor> &list, std::size_t k) {
        return k < list.size() ? list[k] : Tensor();
    };
    const auto of_set = [&](const Tensor &t) { return aux_wire(t.slice(0, j, j + 1).squeeze(0)); };
    Json layers = Json::array();
    std::size_t next = 0;
    for (std::size_t k = 0; k < c.layers.size(); ++k) {
        const auto linear = [&](Json layer) {
            return layer.set("W", aux_wire(c.layers[k].W)).set("b", aux_wire(c.layers[k].b));
        };
        layers.push(linear(Json::object().set("kind", "linear")));
        if (c.act[k] == Activation::identity) {
            continue;
        }
        const ZonoLayerRecord &rec = c.out.layers[next++];
        const Tensor l = entry(given.l, k), u = entry(given.u, k), a = entry(given.alpha, k);
        Json layer = Json::object()
                         .set("l", l.defined() ? aux_wire(l) : of_set(rec.l))
                         .set("u", u.defined() ? aux_wire(u) : of_set(rec.u));
        // the depths of the roots, exp and log are unused at nearest
        if (c.act[k] == Activation::relu) {
            layer.set("kind", "relu");
            if (a.defined()) {
                layer.set("alpha", aux_wire(a));
            }
        } else if (c.act[k] == Activation::reciprocal) {
            layer.set("kind", "reciprocal").set("p", int64_t(60));
        } else if (c.act[k] == Activation::product) {
            const Tensor G = rec.G_in.slice(0, j, j + 1).squeeze(0).matrix_transpose();
            const lean::Zonotope Z(rec.c_in.slice(0, j, j + 1).matrix_transpose(), G);
            layer.set("kind", "product").set("Z", Z.to_json()).set("p", int64_t(60));
            if (rec.dr_in.defined()) {
                layer.set("dr", of_set(rec.dr_in));
            }
        } else {
            layer.set("kind", "exp").set("k", int64_t(30)).set("p", int64_t(60));
            if (lse && k + 1 < c.act.size() && c.act[k + 1] == Activation::reciprocal) {
                // the sums are the next layer
                ++k;
                const ZonoLayerRecord &sums = c.out.layers[next++];
                layer = linear(layer.set("kind", "softmax"))
                            .set("sum_l", of_set(sums.l))
                            .set("sum_u", of_set(sums.u));
            }
        }
        layers.push(layer);
    }
    return layers;
}

/// The request over the interval of set j, with Adam's constants for the steps.
std::vector<lean::Operand> aux_request(const Chain &c, int64_t j, bool lse, int64_t steps,
                                       const Entries &given = {}) {
    const std::string dtype = lean::Tensor(c.x).dtype();
    const auto of_set = [&](const Tensor &t) {
        return lean::Wire(aux_wire(t.slice(0, j, j + 1).squeeze(0)), dtype);
    };
    std::vector<lean::Operand> args{{"layers", lean::Wire(aux_layers(c, j, lse, given), dtype)},
                                    {"x", of_set(c.x)},
                                    {"r", of_set(c.r)}};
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
                             {"step", kStep},
                             {"beta1_pow", lean::Tensor(Tensor::from_data(p1, {steps, 1}))},
                             {"beta2_pow", lean::Tensor(Tensor::from_data(p2, {steps, 1}))},
                             {"adam_floor", numerics::kAdamEpsilon}});
    return args;
}

/// The oracle's bounds of the rows (R, m) over the interval of set j, as (R).
Tensor aux_lower(const Chain &c, int64_t j, bool lse, const Tensor &rows,
                 const Entries &given = {}) {
    std::vector<lean::Operand> args = aux_request(c, j, lse, 0, given);
    args.push_back({"C", lean::Tensor(rows)});
    return lean::ask("neuralNetwork.backwardBound", args)
        .get<lean::Tensor>("lower")
        .gather()
        .squeeze(-1);
}


// The passes --------------------------------------------------------------------------------------

/// The pass of every set, a softmax by its two lines and by its upper line.
void aux_check_pass(const std::string &what, const Chain &c) {
    for (const bool lse : {false, true}) {
        ZonoBackward opt;
        opt.softmax_lse = lse;
        const Tensor mine =
            priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &opt);
        for (int64_t j = 0; j < c.x.shape()[0]; ++j) {
            oracle::check(what + (lse ? ": the pass by the upper line" : ": the pass"),
                          aux_zero(mine.slice(0, j, j + 1).squeeze(0)),
                          aux_zero(aux_lower(c, j, lse, c.rows)));
        }
    }
}

/// The steps on the ReLUs' slopes: the ascent as a whole, then the bound after each step on the
/// gradient of a pass; the number of steps that changed a bound.
int aux_check_steps(const std::string &what, const Chain &c, int64_t steps) {
    int moved = 0;
    const int64_t B = c.x.shape()[0], R = c.rows.shape()[0];
    const std::size_t L = c.act.size();
    const Tensor ascent =
        priv_backward_alpha(c.out, c.net, Tensor(), c.x, c.r, c.rows, steps, kStep);
    for (const bool lse : {false, true}) {
        // the oracle's best bounds and those of every step, set by set
        std::vector<std::vector<Json>> theirs;
        std::vector<Tensor> best;
        const std::string dtype = lean::Tensor(c.x).dtype();
        for (int64_t j = 0; j < B; ++j) {
            std::vector<lean::Operand> args = aux_request(c, j, lse, steps);
            args.push_back({"C", lean::Tensor(c.rows)});
            const lean::Reply reply = lean::ask("neuralNetwork.backwardBound", args);
            best.push_back(reply.get<lean::Tensor>("lower").gather().squeeze(-1));
            theirs.push_back(reply.get<Json>("steps").items);
            if (!lse) {
                oracle::check(what + ": the ascent", aux_zero(ascent.slice(0, j, j + 1).squeeze(0)),
                              aux_zero(best.back()));
            }
        }
        // the start: a slope of 1 where u > -l, per row
        std::vector<Tensor> alpha(L), m1(L), m2(L), g;
        std::size_t next = 0;
        for (std::size_t k = 0; k < L; ++k) {
            if (c.act[k] == Activation::identity) {
                continue;
            }
            // the other activations have no slope to choose
            const ZonoLayerRecord &rec = c.out.layers[next++];
            if (c.act[k] == Activation::relu) {
                const Tensor start = rec.u.greater(rec.l.negative()) + 0.0;
                alpha[k] = start.expand_dims(1).broadcast_to({B, R, start.shape()[1]}) + 0.0;
            }
        }
        // the pass at the slopes, and its gradient
        ZonoBackward opt;
        opt.softmax_lse = lse;
        opt.row_alpha = &alpha;
        const auto pass = [&](std::vector<Tensor> *gradient) {
            opt.g_alpha = gradient;
            return priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &opt);
        };
        Tensor before = pass(nullptr);
        for (int64_t t = 1; t <= steps; ++t) {
            pass(&g);
            priv_adam_slopes(alpha, m1, m2, g, t, kStep);
            const Tensor bound = pass(nullptr);
            moved += int(bound.not_equal(before).sum().item());
            before = bound;
            for (int64_t j = 0; j < B; ++j) {
                for (int64_t i = 0; i < R; ++i) {
                    const Json &step =
                        theirs[std::size_t(j)][std::size_t(i)].items[std::size_t(t - 1)];
                    oracle::check(what + (lse ? ", upper line" : "") + ": step " +
                                      std::to_string(t) + " of row " + std::to_string(i),
                                  bound.slice(0, j, j + 1).slice(1, i, i + 1).item(),
                                  lean::Reply(dtype, step).get<double>("lower"));
                }
            }
        }
    }
    return moved;
}

/// The bounds of every layer's input over one interval, plain and with steps, by all rows at once
/// and row by row, a softmax by either line and a product by its line and by its planes.
void aux_check_bounds(const std::string &what, const Chain &c, int64_t steps, bool lse, bool planes,
                      int64_t bytes) {
    const ZonoBounds mine = priv_crown_bounds(c.out, c.net, c.x, c.r, steps, kStep, bytes, kInf,
                                              lse, nullptr, planes, kStart);
    std::vector<lean::Operand> args = aux_request(c, 0, lse, steps);
    if (planes) {
        args.push_back({"product_start", kStart});
    }
    const std::vector<lean::Reply> theirs =
        lean::ask("neuralNetwork.crownBounds", args).list("layers");
    // every layer with an activation, in the oracle's order
    std::size_t next = 0;
    for (std::size_t k = 0; k < c.act.size(); ++k) {
        test::check(mine.l[k].defined() == (c.act[k] != Activation::identity),
                    what + ": bounds of the activation layers alone");
        if (c.act[k] == Activation::identity) {
            continue;
        }
        const std::string at = what + ", layer " + std::to_string(k);
        test::check(next < theirs.size(), at + ": the oracle has bounds");
        const lean::Reply &layer = theirs[next++];
        const Tensor l = layer.get<lean::Tensor>("l").gather().reshape(mine.l[k].shape());
        const Tensor u = layer.get<lean::Tensor>("u").gather().reshape(mine.u[k].shape());
        oracle::check(at + ": l", aux_zero(mine.l[k]), aux_zero(l));
        oracle::check(at + ": u", aux_zero(mine.u[k]), aux_zero(u));
    }
    test::check(next == theirs.size(), what + ": every layer of the oracle's");
}


// The lists per layer -----------------------------------------------------------------------------

/// Random numbers in [1/4, 1], as slopes and mixes.
Tensor aux_share(oracle::Random &rnd, int64_t rows, int64_t cols) {
    return (rnd.matrix(rows, cols).abs() * 0.5 + 0.25).minimum(1.0);
}

/// The list's first entries. `all` still holds the others, whose places in the vector's memory
/// stay as they were: a read beyond the end gets the entry that was left out.
std::vector<Tensor> aux_first(const std::vector<Tensor> &all, std::size_t entries) {
    std::vector<Tensor> out = all;
    out.resize(entries);
    return out;
}

/// The list without the entry of layer k.
std::vector<Tensor> aux_without(std::vector<Tensor> all, std::size_t k) {
    all[k] = Tensor();
    return all;
}

/// The lists that a caller may give for the L layers: whole, cut, empty and with a gap.
std::vector<std::vector<Tensor>> aux_lists(const std::vector<Tensor> &all) {
    std::vector<std::vector<Tensor>> out;
    for (std::size_t entries = 0; entries <= all.size(); ++entries) {
        out.push_back(aux_first(all, entries));
    }
    for (std::size_t k = 0; k < all.size(); ++k) {
        out.push_back(aux_without(all, k));
    }
    return out;
}

/// The entry of layer k of set 0 or row i, undefined where the list has none.
Tensor aux_entry(const std::vector<Tensor> &list, std::size_t k, int64_t i = -1) {
    if (k >= list.size() || !list[k].defined()) {
        return {};
    }
    const Tensor t = list[k].squeeze(0);
    return i < 0 ? t : t.slice(0, i, i + 1).squeeze(0);
}

/// The ReLUs' lower slopes, per set and per row, and the layers' bounds.
void aux_check_slopes(oracle::Random &rnd, const Chain &c) {
    const std::size_t L = c.act.size();
    const int64_t R = c.rows.shape()[0];
    // slopes other than CROWN's, bounds other than the record's
    std::vector<Tensor> alpha(L), row_alpha(L);
    ZonoBounds bounds;
    bounds.l.resize(L);
    bounds.u.resize(L);
    std::size_t next = 0;
    for (std::size_t k = 0; k < L; ++k) {
        if (c.act[k] == Activation::identity) {
            continue;
        }
        const ZonoLayerRecord &rec = c.out.layers[next++];
        const int64_t n = rec.l.shape()[1];
        // one list for all rows, one per row, and bounds of three quarters
        alpha[k] = aux_share(rnd, 1, n);
        row_alpha[k] = aux_share(rnd, R, n).expand_dims(0);
        bounds.l[k] = rec.l * 0.75;
        bounds.u[k] = rec.u * 0.75;
    }
    // one slope per neuron for all the rows
    for (const std::vector<Tensor> &list : aux_lists(alpha)) {
        Entries given;
        for (std::size_t k = 0; k < L; ++k) {
            given.alpha.push_back(aux_entry(list, k));
        }
        oracle::check(
            "a list of slopes",
            aux_zero(
                priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, &list).squeeze(0)),
            aux_zero(aux_lower(c, 0, false, c.rows, given)));
    }
    for (const std::vector<Tensor> &list : aux_lists(row_alpha)) {
        ZonoBackward opt;
        opt.row_alpha = &list;
        const Tensor mine =
            priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &opt);
        for (int64_t i = 0; i < R; ++i) {
            Entries given;
            for (std::size_t k = 0; k < L; ++k) {
                given.alpha.push_back(aux_entry(list, k, i));
            }
            oracle::check("a list of slopes per row", aux_zero(mine.squeeze(0).slice(0, i, i + 1)),
                          aux_zero(aux_lower(c, 0, false, c.rows.slice(0, i, i + 1), given)));
        }
    }
    const std::vector<std::vector<Tensor>> lower = aux_lists(bounds.l), upper = aux_lists(bounds.u);
    for (std::size_t v = 0; v < lower.size(); ++v) {
        const ZonoBounds list{lower[v], upper[v]};
        ZonoBackward opt;
        opt.bounds = &list;
        Entries given;
        for (std::size_t k = 0; k < L; ++k) {
            given.l.push_back(aux_entry(list.l, k));
            given.u.push_back(aux_entry(list.u, k));
        }
        oracle::check(
            "a list of bounds",
            aux_zero(priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &opt)
                         .squeeze(0)),
            aux_zero(aux_lower(c, 0, false, c.rows, given)));
    }
}

/// A node's signs and multipliers: a layer without signs is not split, and one without multipliers
/// has the oracle's bound at the neurons' sides.
void aux_check_signs(const Chain &c) {
    const std::size_t L = c.act.size();
    const int64_t R = c.rows.shape()[0];
    // the crossing neurons in turn on one side, on the other and unsplit
    std::vector<Tensor> sign(L), beta(L);
    std::size_t next = 0;
    for (std::size_t k = 0; k < L; ++k) {
        if (c.act[k] != Activation::relu) {
            next += c.act[k] != Activation::identity;
            continue;
        }
        const ZonoLayerRecord &rec = c.out.layers[next++];
        // the turn changes at each crossing neuron
        std::vector<double> v = (priv_crossing(rec.l, rec.u) + 0.0).data();
        double turn = 1;
        for (double &s : v) {
            const bool crosses = s > 0;
            s *= turn;
            turn = !crosses ? turn : turn > 0 ? -1 : turn < 0 ? 0 : 1;
        }
        sign[k] = Tensor::from_data(v, rec.l.shape());
        beta[k] = Tensor::ones({1, R, rec.l.shape()[1]}) * 0.5;
    }
    // the oracle's bound at the signs, as bounds that end at 0
    const auto expected = [&](const std::vector<Tensor> &signs) {
        Entries given;
        std::size_t at = 0;
        for (std::size_t k = 0; k < L; ++k) {
            given.l.emplace_back();
            given.u.emplace_back();
            if (c.act[k] == Activation::identity) {
                continue;
            }
            const ZonoLayerRecord &rec = c.out.layers[at++];
            const Tensor s = aux_entry(signs, k);
            if (s.defined()) {
                const Tensor l = rec.l.squeeze(0), u = rec.u.squeeze(0), zero = l.zeros_like();
                given.l[k] = Tensor::where(s.less(zero), zero, l);
                given.u[k] = Tensor::where(s.greater(zero), zero, u);
            }
        }
        return aux_zero(aux_lower(c, 0, false, c.rows, given));
    };
    const auto pass = [&](const std::vector<Tensor> &signs, const std::vector<Tensor> *multipliers,
                          std::vector<Tensor> *gradient) {
        ZonoBackward opt;
        opt.split_sign = &signs;
        opt.beta = multipliers;
        opt.g_beta = gradient;
        return aux_zero(priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &opt)
                            .squeeze(0));
    };
    for (const std::vector<Tensor> &list : aux_lists(sign)) {
        oracle::check("a list of signs", pass(list, nullptr, nullptr), expected(list));
    }
    // no gradient in multipliers that the pass does not have (the checks have no oracle number)
    std::vector<Tensor> unasked;
    oracle::check("signs without multipliers", pass(sign, nullptr, &unasked), expected(sign));
    test::check(unasked.empty(), "signs without multipliers: no gradient in them");
    ZonoBackward unsigned_;
    unsigned_.beta = &beta;
    unsigned_.g_beta = &unasked;
    oracle::check(
        "multipliers without signs",
        aux_zero(priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &unsigned_)
                     .squeeze(0)),
        aux_zero(aux_lower(c, 0, false, c.rows)));
    test::check(unasked.empty(), "multipliers without signs: no gradient in them");
    // the multipliers left out, one of a layer that is no ReLU too
    const std::vector<Tensor> none = aux_first(beta, 0);
    oracle::check("no multiplier in the list", pass(sign, &none, nullptr), expected(sign));
    for (std::size_t k = 0; k < L; ++k) {
        // all others zero, as if left out
        std::vector<Tensor> zeros = beta, gap = beta;
        for (std::size_t j = 0; j < L; ++j) {
            if (j != k && beta[j].defined()) {
                zeros[j] = beta[j] * 0.0;
                gap[j] = Tensor();
            }
        }
        std::vector<Tensor> g_zeros, g_gap;
        oracle::check("a list of multipliers with gaps", pass(sign, &gap, &g_gap),
                      pass(sign, &zeros, &g_zeros));
    }
}

/// The affine rows at chosen neurons: those of the layers in the list alone, for a list of any
/// length (the check has no oracle number).
void aux_check_affine_at(const Chain &c) {
    const std::size_t L = c.act.size();
    // four neurons of each ReLU layer
    std::vector<std::vector<int64_t>> all(L);
    for (std::size_t k = 0; k < L; ++k) {
        if (c.act[k] == Activation::relu) {
            all[k] = {0, 1, 2, 3};
        }
    }
    for (std::size_t entries = 0; entries <= L; ++entries) {
        std::vector<std::vector<int64_t>> at = all;
        at.resize(entries);
        // the pass with the list, which leaves its bound as it is
        ZonoAffineRows rows;
        ZonoBackward opt;
        opt.affine_at = &at;
        opt.affine = &rows;
        oracle::check(
            "a list of affine rows",
            aux_zero(priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &opt)
                         .squeeze(0)),
            aux_zero(aux_lower(c, 0, false, c.rows)));
        for (std::size_t k = 0; k < L; ++k) {
            test::check(rows.lambda[k].defined() == (k < entries && !all[k].empty()),
                        "affine rows at the layers of the list alone");
        }
    }
}

/// The products' mixes and sides: a layer without an entry takes the set's line.
void aux_check_mixes(oracle::Random &rnd, const Chain &c) {
    const std::size_t L = c.act.size();
    const int64_t R = c.rows.shape()[0];
    std::vector<Tensor> mix(L), side(L);
    for (std::size_t k = 0; k < L; ++k) {
        if (c.act[k] == Activation::product) {
            mix[k] = aux_share(rnd, R, 2).expand_dims(0);
            side[k] = aux_share(rnd, R, 2).expand_dims(0);
        }
    }
    const Tensor line = aux_zero(aux_lower(c, 0, false, c.rows));
    const auto pass = [&](const std::vector<Tensor> &mixes) {
        ZonoBackward opt;
        opt.product_mix = &mixes;
        opt.product_side = &side;
        return aux_zero(priv_backward_lower(c.out, c.net, Tensor(), c.x, c.r, c.rows, nullptr, &opt)
                            .squeeze(0));
    };
    test::check(pass(mix).not_equal(line).sum().item() > 0, "the planes change the pass");
    oracle::check("no mix in the list", pass(aux_first(mix, 0)), line);
    oracle::check("undefined mixes", pass(std::vector<Tensor>(L)), line);
}


// The refusals ------------------------------------------------------------------------------------

/// The oracle's best bounds (R) of set 0 after 0, 1, ..., `steps` steps on the slopes.
std::vector<Tensor> aux_ascents(const Chain &c, int64_t steps) {
    const int64_t R = c.rows.shape()[0];
    std::vector<Tensor> best{aux_lower(c, 0, false, c.rows)};
    std::vector<lean::Operand> args = aux_request(c, 0, false, steps);
    args.push_back({"C", lean::Tensor(c.rows)});
    const std::vector<Json> theirs =
        lean::ask("neuralNetwork.backwardBound", args).get<Json>("steps").items;
    const std::string dtype = lean::Tensor(c.x).dtype();
    // a row's bound after each step, and the best so far
    for (int64_t t = 0; t < steps; ++t) {
        std::vector<double> at;
        for (int64_t i = 0; i < R; ++i) {
            const Json &step = theirs[std::size_t(i)].items[std::size_t(t)];
            at.push_back(lean::Reply(dtype, step).get<double>("lower"));
        }
        best.push_back(best.back().maximum(Tensor::from_data(at, {R})));
    }
    return best;
}

/// Beyond the net's deadline no pass gives a bound.
void aux_check_deadline(const Chain &c) {
    Chain late = c;
    late.net.deadline = 0;
    const auto refused = [&](const std::string &what, const auto &call) {
        test::check(test::raises(call, Error::deadline), what + " beyond the deadline is refused");
    };
    refused("the pass",
            [&] { priv_backward_lower(late.out, late.net, Tensor(), late.x, late.r, late.rows); });
    refused("the ascent", [&] {
        priv_backward_alpha(late.out, late.net, Tensor(), late.x, late.r, late.rows, 2, kStep);
    });
}

/// The ascent's two deadlines: beyond its own it gives the bound of the first pass, beyond the
/// net's before the first pass none, and at any later moment the best bound so far.
void aux_check_ascent_deadlines(const Chain &c) {
    constexpr int64_t kSteps = 60;
    constexpr int kMoments = 40;
    const std::vector<Tensor> best = aux_ascents(c, kSteps);
    const auto ascent = [&](int64_t steps, double net_deadline, double deadline) {
        Chain at = c;
        at.net.deadline = net_deadline;
        return aux_zero(priv_backward_alpha(at.out, at.net, Tensor(), at.x, at.r, at.rows, steps,
                                            kStep, deadline)
                            .squeeze(0));
    };
    for (const int64_t steps : {0, 1, 3}) {
        const std::string what = "the ascent of " + std::to_string(steps) + " steps";
        oracle::check(what, ascent(steps, kInf, kInf), aux_zero(best[std::size_t(steps)]));
        oracle::check(what + " beyond its deadline", ascent(steps, kInf, -kInf), aux_zero(best[0]));
        test::check(test::raises([&] { ascent(steps, -kInf, kInf); }, Error::deadline),
                    what + " beyond the net's deadline is refused");
    }
    // the net's deadline at moments of the ascent, in a pass or in its reverse
    double started = now_seconds();
    ascent(kSteps, kInf, kInf);
    const double whole = now_seconds() - started;
    int refused = 0, stopped = 0;
    for (int m = 1; m <= kMoments; ++m) {
        Tensor bound;
        started = now_seconds();
        const double end = started + whole * m / (kMoments + 1);
        if (test::raises([&] { bound = ascent(kSteps, end, kInf); }, Error::deadline)) {
            ++refused;
            continue;
        }
        // the oracle's best bound after some number of steps
        std::size_t t = 0;
        while (t < best.size() && bound.data() != aux_zero(best[t]).data()) {
            ++t;
        }
        test::check(t < best.size(), "stopped in the ascent: the best bound of the steps so far");
        stopped += t + 1 < best.size() ? 1 : 0;
    }
    // a busy machine may reach the first moments before the first pass ends
    test::check(refused <= kMoments / 8, "stopped in the ascent: a bound, not a refusal, but " +
                                             std::to_string(refused) + " refusals");
    test::check(stopped > 0, "the deadline stops the ascent");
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
        int moved = 0;
        for (const std::string &kinds : aux_orders()) {
            for (const int64_t sets : {1, 3}) {
                const std::string what = kinds + ", " + std::to_string(sets) + " sets";
                test::run_case(what, [&] {
                    const Chain c = aux_chain(rnd, kinds, sets);
                    aux_check_pass(what, c);
                    moved += aux_check_steps(what, c, 3);
                });
            }
        }
        test::check(moved > 100, "the steps move the bounds");
        // the lists: ReLUs with a layer without activation between them and as the last one
        for (const std::string kinds : {"rrr", "riri", "irir"}) {
            test::run_case("the lists of " + kinds, [&] {
                const Chain c = aux_chain(rnd, kinds, 1);
                aux_check_slopes(rnd, c);
                aux_check_signs(c);
                aux_check_affine_at(c);
                aux_check_deadline(c);
                aux_check_ascent_deadlines(c);
            });
        }
        for (const std::string kinds : {"pp", "prp", "ipi"}) {
            test::run_case("the mixes of " + kinds,
                           [&] { aux_check_mixes(rnd, aux_chain(rnd, kinds, 1)); });
        }
    });
    oracle::run("neuralNetwork.crownBounds", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        for (const std::string &kinds : aux_orders()) {
            test::run_case("the layers of " + kinds, [&] {
                const Chain c = aux_chain(rnd, kinds, 1);
                for (const int64_t steps : {0, 2}) {
                    aux_check_bounds(kinds + ", all rows", c, steps, true, true, kAll);
                    aux_check_bounds(kinds + ", row by row", c, steps, false, false, 1);
                }
            });
        }
    });
    return test::finish("CROWN's passes on every order of layers against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

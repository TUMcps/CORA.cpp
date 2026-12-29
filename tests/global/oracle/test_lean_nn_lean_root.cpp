// test_lean_nn_lean_root - verify's first check of the root against CORALean
//
// lean_root_check bounds each box by one zonotope with a generator per moved input. The margin that
// verify reports (lean_root_margin) is, bit for bit, the one of the oracle's
// neuralNetwork.evaluateGraph on that zonotope, every error a generator: chains and residual
// networks, all inputs moved and some fixed. The verdict follows the margin and is that of
// neuralNetwork.rootCheck: at a margin of zero the check proves nothing, at the next number above
// zero it answers "unsat". With several boxes and polytopes every row of every box is compared, and
// one polytope that does not hold keeps the check from proving the property. A box that is a point
// has no generator and is left to the search, as one whose generators do not fit the memory. Not
// served: slots limited by the memory.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/lean_root_check

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "nn_graph_testing.h"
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The options of the first check, which alone can prove: no iteration of the search follows.
NnVerifyOptions aux_first_options() {
    NnVerifyOptions o = aux_options();
    o.lean_root_check = true;
    o.verified_margin = 0.0;
    o.max_verif_iter = 1;
    return o;
}

/// verify with the first check.
NnVerifyResult aux_first_check(const NeuralNetwork &nn, const NnProperty &p) {
    return nn.verify(p, 1e6, aux_first_options());
}

/// The property with the first `fixed` inputs at their center.
NnProperty aux_fix(NnProperty p, int64_t fixed) {
    const Tensor c = (p.lo + p.hi) * 0.5;
    const std::vector<double> at = c.data();
    std::vector<double> lo = p.lo.data(), hi = p.hi.data();
    for (std::size_t i = 0; i < std::size_t(fixed); ++i) {
        lo[i] = hi[i] = double(float(at[i]));
    }
    p.lo = Tensor::like(c, lo, c.shape());
    p.hi = Tensor::like(c, hi, c.shape());
    return p;
}

/// The oracle's margins (1, K) of the one polytope: a generator per moved input.
Tensor aux_oracle_margins(const NeuralNetwork &nn, const NnProperty &p) {
    // 1. the zonotope of the moved inputs
    const int64_t n = p.lo.shape()[1], K = p.A.shape()[1], m = p.A.shape()[2];
    const std::vector<double> r = ((p.hi - p.lo) * 0.5).data();
    std::vector<double> G;
    int64_t q = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (r[std::size_t(i)] > 0) {
            G.resize(G.size() + std::size_t(n), 0.0);
            G[std::size_t(q * n + i)] = r[std::size_t(i)];
            ++q;
        }
    }
    const cora::sets::Zonotope X(((p.lo + p.hi) * 0.5).reshape({n}), Tensor::like(p.lo, G, {q, n}));

    // 2. the oracle's output set, and the lower bounds of A y - b over it
    const std::vector<bool> none(nn.pairs().layers.size(), false);
    const lean::Zonotope Y = lean::evaluate_graph(aux_graph(nn, none), lean::Zonotope(X));
    const Tensor AT = p.A.reshape({K, m}).matrix_transpose();
    const Tensor c = Y.center().gather().matrix_transpose(),
                 g = Y.generators().gather().matrix_transpose();
    const Tensor dr = Y.error().sup().gather().matrix_transpose();
    return c.matmul(AT) - g.matmul(AT).abs().sum(0).reshape({1, K}) - p.b.reshape({1, K}) -
           dr.matmul(AT.abs());
}

/// The margin that the run decided with: the rounding error that verify estimates, as the options
/// ask for 0.
double aux_margin(const NnVerifyResult &r) { return r.stats.at("peak_rounding"); }

/// The oracle's own verdict on the property (one polytope) at the margin.
bool aux_oracle_verdict(const NeuralNetwork &nn, const NnProperty &p, double margin) {
    const int64_t n = p.lo.shape()[1], K = p.A.shape()[1], m = p.A.shape()[2];
    const std::vector<bool> none(nn.pairs().layers.size(), false);
    return lean::root_check(aux_graph(nn, none), p.lo.reshape({n, 1}), p.hi.reshape({n, 1}),
                            p.A.reshape({K, m}), p.b.reshape({K, 1}), K, margin);
}

/// The margin and the verdict of the first check at the property.
void aux_check_margin(const std::string &what, const NeuralNetwork &nn, const NnProperty &p) {
    const NnVerifyResult r = aux_first_check(nn, p);
    const bool ran = r.stats.count("lean_root_margin") > 0;
    test::check(ran, what + ": the first check ran");
    if (!ran) {
        return;
    }
    const double margin = r.stats.at("lean_root_margin");
    oracle::check(what + " margin", Tensor::like(p.lo, {margin}, {1, 1}),
                  aux_oracle_margins(nn, p).max(1).reshape({1, 1}));
    const bool safe = margin > aux_margin(r);
    test::check((r.stats.count("lean_root_verified") > 0) == safe,
                what + ": it proves the property exactly above the margin");
    test::check(!safe || r.status == "unsat", what + ": the verdict is unsat");
    test::check(aux_oracle_verdict(nn, p, aux_margin(r)) == safe, what + ": the oracle's verdict");
}

/// The property (one row) moved to the margin that decides, and to the next numbers on both sides.
void aux_check_edge(const std::string &what, const NeuralNetwork &nn, NnProperty p) {
    p.b = p.b * 0.0;
    const NnVerifyResult r = aux_first_check(nn, p);
    if (r.stats.count("lean_root_margin") == 0) {
        test::check(false, what + ": the first check ran");
        return;
    }
    const double at = r.stats.at("lean_root_margin"), inf = std::numeric_limits<double>::infinity();
    // the estimate grows with |b|: that at the edge itself
    p.b = Tensor::like(p.b, {at}, p.b.shape());
    const double edge = at - aux_margin(aux_first_check(nn, p));
    for (const double b : {std::nextafter(edge, -inf), edge, std::nextafter(edge, inf), at}) {
        p.b = Tensor::like(p.b, {b}, p.b.shape());
        const NnVerifyResult e = aux_first_check(nn, p);
        const bool proved = e.stats.count("lean_root_verified") > 0;
        test::check(proved == (at - b > aux_margin(e)), what + ": only above the margin it proves");
        test::check(e.stats.at("lean_root_margin") == at - b, what + ": the margin at the edge");
        // another backend's margin differs in the last bits
        test::check(std::string(p.b.backend_name()) != "lean" ||
                        proved == aux_oracle_verdict(nn, p, aux_margin(e)),
                    what + ": the oracle's verdict at the edge");
    }
}

/// Three boxes with two polytopes of two rows each: every row of every box against the oracle, and
/// the verdict that all boxes and polytopes hold. `broken` (box, polytope) alone does not hold; at
/// -1 all do. A box that fails ends the check, the boxes after it are left out.
void aux_check_boxes(oracle::Random &rnd, const std::string &what, const NeuralNetwork &nn,
                     int64_t broken) {
    // 1. the property: the polytopes of a box are not next to each other
    const int64_t n = nn.input_dim(), m = nn.output_dim(), boxes = 3;
    NnProperty p = aux_property(rnd, n, m, boxes, 0.25, 2, 0.0);
    // the first input moves an eighth as far as the others
    std::vector<double> part(static_cast<std::size_t>(n), 1.0);
    part[0] = 0.125;
    const Tensor mid = (p.lo + p.hi) * 0.5;
    const Tensor r = ((p.hi - p.lo) * 0.5).multiply(Tensor::like(p.lo, part, {1, n}));
    p.lo = aux_binary32(mid - r);
    p.hi = aux_binary32(mid + r);
    const int64_t P = 2 * boxes, K = 2;
    std::vector<double> b;
    p.poly_case.clear();
    for (int64_t i = 0; i < P; ++i) {
        p.poly_case.push_back(i % boxes);
        b.insert(b.end(), {i == broken ? 20.0 : -20.0, i == broken ? 20.0 : -20.0});
    }
    p.A = rnd.matrix(P * K, m).reshape({P, K, m});
    p.b = Tensor::like(p.b, b, {P, K});

    // 2. the check with its record
    ZonotackTrace trace;
    priv_trace_zonotack(&trace);
    const NnVerifyResult run = aux_first_check(nn, p);
    priv_trace_zonotack(nullptr);

    // 3. the boxes up to the first that fails, each with the margins of all rows
    const int64_t last = broken < 0 ? boxes - 1 : broken % boxes;
    test::check(int64_t(trace.lean_root.size()) == last + 1,
                what + ": the boxes that were checked");
    bool holds = true;
    for (std::size_t i = 0; i < trace.lean_root.size(); ++i) {
        const int64_t k = trace.lean_root_cases[i];
        test::check(k == int64_t(i), what + ": the boxes in their order");
        NnProperty one;
        one.lo = p.lo.slice(0, k, k + 1);
        one.hi = p.hi.slice(0, k, k + 1);
        one.A = p.A.reshape({1, P * K, m});
        one.b = p.b.reshape({1, P * K});
        oracle::check(what + " box " + std::to_string(k), trace.lean_root[i].reshape({1, P * K}),
                      aux_oracle_margins(nn, one));
        // the oracle's verdict on each of the box's polytopes
        for (int64_t j = k; j < P; j += boxes) {
            one.A = p.A.slice(0, j, j + 1);
            one.b = p.b.slice(0, j, j + 1);
            const bool safe = aux_oracle_verdict(nn, one, aux_margin(run));
            test::check(safe == (j != broken), what + ": the oracle's verdict on a polytope");
            holds = holds && safe;
        }
    }
    test::check(holds == (broken < 0), what + ": a property that holds but for the broken one");
    test::check((run.stats.count("lean_root_verified") > 0) == holds,
                what + ": the check proves exactly that");
    test::check((run.status == "unsat") == holds, what + ": the verdict");
}

/// The network with all inputs moved, then some fixed, then all.
void aux_check_net(oracle::Random &rnd, const std::string &what, const NeuralNetwork &nn) {
    const int64_t n = nn.input_dim(), m = nn.output_dim();
    // one row and two, a property that holds by far and one that does not
    for (const int64_t K : {int64_t(1), int64_t(2)}) {
        for (const double offset : {-20.0, 0.0}) {
            const NnProperty p = aux_property(rnd, n, m, 1, 0.25, K, offset);
            for (int64_t fixed = 0; fixed < n; ++fixed) {
                aux_check_margin(what + ", K " + std::to_string(K) + ", offset " +
                                     std::to_string(offset) + ", fixed " + std::to_string(fixed),
                                 nn, aux_fix(p, fixed));
            }
        }
    }
    // several boxes and polytopes: all hold, or one alone does not
    for (int64_t broken = -1; broken < 6; ++broken) {
        aux_check_boxes(rnd, what + ", broken " + std::to_string(broken), nn, broken);
    }
    const NnProperty p = aux_property(rnd, n, m, 1, 0.25, 1, 0.0);
    // a point: no generator, the search decides it
    const NnVerifyResult r = aux_first_check(nn, aux_fix(p, n));
    test::check(r.stats.count("lean_root_margin") == 0 && r.stats.count("lean_root_verified") == 0,
                what + ": a point is left to the search");
}

/// The first check at a memory of its generators, 2 times 8 bytes per moved input and neuron of the
/// widest layer: it runs with the oracle's margin, and with one byte less the search is left alone.
void aux_check_memory(oracle::Random &rnd) {
    // as many neurons as inputs: every error has its slot at this memory too
    const int64_t n = 4;
    const NeuralNetwork nn = aux_net(rnd, {n, n, 2}, 0.8);
    for (const double offset : {-20.0, 20.0}) {
        for (int64_t fixed = 0; fixed < n; ++fixed) {
            const NnProperty p = aux_fix(aux_property(rnd, n, 2, 1, 0.25, 1, offset), fixed);
            const std::string what = "memory, offset " + std::to_string(offset) + ", fixed " +
                                     std::to_string(fixed) + ": ";
            const int64_t bytes = 8 * 2 * (n - fixed) * n;
            for (const int64_t less : {0, 1}) {
                NnVerifyOptions o = aux_first_options();
                o.batch_memory_budget = 4 * (bytes - less);
                const NnVerifyResult r = nn.verify(p, 1e6, o);
                // it ran or was left out, and proved only what holds
                test::check(int64_t(r.stats.count("lean_root_margin")) == 1 - less,
                            what + "the check runs exactly where its generators fit");
                test::check(int64_t(r.stats.count("fallback_lean_root")) == less,
                            what + "a check left out is counted");
                test::check((r.stats.count("lean_root_verified") > 0) == (less == 0 && offset < 0),
                            what + "only a check that ran proves");
                test::check(offset < 0 || r.status != "unsat", what + "a broken property is open");
                if (less == 0 && fixed == 0) {
                    oracle::check(what + "margin",
                                  Tensor::like(p.lo, {r.stats.at("lean_root_margin")}, {1, 1}),
                                  aux_oracle_margins(nn, p));
                }
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.evaluateGraph")) {
        return 0;
    }

    // the chains and the residual networks
    const auto each = [](oracle::Random &rnd, const auto &check_net) {
        check_net("chain", aux_net(rnd, {3, 8, 8, 3}, 0.6));
        check_net("wide chain", aux_net(rnd, {4, 40, 24, 2}, 0.4));
        for (int kind = 0; kind < 3; ++kind) {
            check_net("residual network " + std::to_string(kind), aux_graph_net(rnd, kind));
        }
    };
    // the margins and the verdicts
    oracle::run("neuralNetwork.evaluateGraph", [&](oracle::Random &rnd) {
        each(rnd, [&](const std::string &what, const NeuralNetwork &nn) {
            aux_check_net(rnd, what, nn);
        });
        aux_check_memory(rnd);
    });
    // the verdicts at the edge
    oracle::run("neuralNetwork.rootCheck", [&](oracle::Random &rnd) {
        each(rnd, [&](const std::string &what, const NeuralNetwork &nn) {
            aux_check_edge(what, nn,
                           aux_property(rnd, nn.input_dim(), nn.output_dim(), 1, 0.25, 1, 0.0));
        });
    });
    return test::finish("the first check of the root against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

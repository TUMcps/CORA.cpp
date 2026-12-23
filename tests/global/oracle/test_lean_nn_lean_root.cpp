// test_lean_nn_lean_root - verify's first check of the root against CORALean
//
// lean_root_check bounds each box by one zonotope with a generator per moved input. The margin that
// verify reports (lean_root_margin) is, bit for bit, the one of the oracle's
// neuralNetwork.evaluateGraph on that zonotope, every error a generator: chains and residual
// networks, all inputs moved and some fixed. The verdict follows the margin and is that of
// neuralNetwork.rootCheck: at a margin of zero the check proves nothing, at the next number above
// zero it answers "unsat". A box that is a point has no generator and is left to the search. Not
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

/// verify with the first check, which alone can prove: no iteration of the search follows.
NnVerifyResult aux_first_check(const NeuralNetwork &nn, const NnProperty &p) {
    NnVerifyOptions o = aux_options();
    o.lean_root_check = true;
    o.verified_margin = 0.0;
    o.max_verif_iter = 1;
    return nn.verify(p, 1e6, o);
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

/// The oracle's own verdict on the property (one polytope).
bool aux_oracle_verdict(const NeuralNetwork &nn, const NnProperty &p) {
    const int64_t n = p.lo.shape()[1], K = p.A.shape()[1], m = p.A.shape()[2];
    const std::vector<bool> none(nn.pairs().layers.size(), false);
    return lean::root_check(aux_graph(nn, none), p.lo.reshape({n, 1}), p.hi.reshape({n, 1}),
                            p.A.reshape({K, m}), p.b.reshape({K, 1}), K, 0.0);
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
    test::check((r.stats.count("lean_root_verified") > 0) == (margin > 0),
                what + ": it proves the property exactly at a positive margin");
    test::check(!(margin > 0) || r.status == "unsat", what + ": the verdict is unsat");
    test::check(aux_oracle_verdict(nn, p) == (margin > 0), what + ": the oracle's verdict");
}

/// The property (one row) moved to a margin of zero, and to the next numbers on both sides.
void aux_check_edge(const std::string &what, const NeuralNetwork &nn, NnProperty p) {
    p.b = p.b * 0.0;
    const NnVerifyResult r = aux_first_check(nn, p);
    if (r.stats.count("lean_root_margin") == 0) {
        test::check(false, what + ": the first check ran");
        return;
    }
    const double at = r.stats.at("lean_root_margin"), inf = std::numeric_limits<double>::infinity();
    for (const double b : {std::nextafter(at, -inf), at, std::nextafter(at, inf)}) {
        p.b = Tensor::like(p.b, {b}, p.b.shape());
        const NnVerifyResult e = aux_first_check(nn, p);
        const bool proved = e.stats.count("lean_root_verified") > 0;
        test::check(proved == (b < at), what + ": at the edge only a margin above zero proves");
        test::check(e.stats.at("lean_root_margin") == at - b, what + ": the margin at the edge");
        // another backend's margin differs in the last bits
        test::check(std::string(p.b.backend_name()) != "lean" ||
                        proved == aux_oracle_verdict(nn, p),
                    what + ": the oracle's verdict at the edge");
    }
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
    const NnProperty p = aux_property(rnd, n, m, 1, 0.25, 1, 0.0);
    // a point: no generator, the search decides it
    const NnVerifyResult r = aux_first_check(nn, aux_fix(p, n));
    test::check(r.stats.count("lean_root_margin") == 0 && r.stats.count("lean_root_verified") == 0,
                what + ": a point is left to the search");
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

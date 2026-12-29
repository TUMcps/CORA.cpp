// test_lean_nn_verify_pgd - verify's attacks "pgd", "fgsm" and "center" against CORALean
//
// The attacks of priv_verify_attacks.cpp on an NnProblem against the oracle's
// neuralNetwork.verifyPgd (Float.SetBasedNet.verifyPgd), bit for bit on lean: the counterexample
// and its output, the steps, evaluations and confirm checks, and every descent (per row its last
// point, best point and best loss). The oracle's inputs: the network (dense ReLU chains), the
// property (binary32 intervals), the options, NnProblem::attack_batch, the rounds (deterministic
// mode: the deadline at infinity), the uniform draws (through priv_trace_pgd) and the C library's
// pow(0.9, s) and pow(0.999, s) of Adam. The options vary the steps and their decays, momentum,
// step sizes, hops, the polish, targeted restarts, the confirm checks and the memory's batch;
// per-case margins, FGSM and the centers as well. A zero is compared as +0. Hops over intervals
// far apart: every hop starts from points in the intervals of the rows it takes them as (the
// elite reorders the points, their rows go along), also checked without the oracle.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   16-December-2026
// Reviewed:      ---

// ORACLE: nn/@neuralNetwork/computePGDAttack.m [reals]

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
#include <memory>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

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

/// A property of `cases` intervals of half-width `w` around random centers and `polys` polytopes
/// per case of K = 1 or 2 rows each (y_0 - y_j <= offset, or y_0 <= offset and -y_j <= offset).
NnProperty aux_property(oracle::Random &rnd, int64_t n, int64_t m, int64_t cases, int64_t polys,
                        double w, int64_t K, double offset) {
    NnProperty p;
    const Tensor c = aux_binary32(rnd.matrix(cases, n) * 0.25);
    p.lo = aux_binary32(c - w);
    p.hi = aux_binary32(c + w);
    // the polytopes of each case
    std::vector<double> A, b;
    for (int64_t k = 0; k < cases; ++k) {
        for (int64_t q = 0; q < polys; ++q) {
            p.poly_case.push_back(k);
            std::vector<double> rows(std::size_t(K * m), 0.0);
            const auto j = std::size_t(1 + (k + q) % (m - 1));
            rows[0] = 1.0;
            rows[K == 1 ? j : std::size_t(m) + j] = -1.0;
            A.insert(A.end(), rows.begin(), rows.end());
            for (int64_t r = 0; r < K; ++r) {
                b.push_back(offset + 0.05 * double(q));
            }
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
    const int64_t n = p.lo.shape()[1], m = p.A.shape()[2], K = p.A.shape()[1];
    std::vector<double> u(std::size_t(2000 * n));
    for (double &v : u) {
        v = rnd.uniform(0.0, 1.0);
    }
    const Tensor lo = p.lo.slice(0, 0, 1), hi = p.hi.slice(0, 0, 1);
    const Tensor x = lo + (hi - lo).multiply(Tensor::like(lo, u, {2000, n}));
    const Tensor row = p.A.reshape({p.A.shape()[0] * K, m}).slice(0, 0, 1);
    return nn.evaluate(x).multiply(row).sum(1).min().item();
}

/// The attack's options at a small scale: few steps and restarts, CORA's decays.
NnVerifyOptions aux_options() {
    NnVerifyOptions o;
    o.dtype = DType::float64;
    o.pgd_steps = 8;
    o.pgd_restarts = 3;
    o.pgd_decay_at = {0.5, 0.75};
    o.max_candidates = 8;
    return o;
}

/// A value of CORA.cpp as the oracle prints it: a zero as +0.
Tensor aux_plain(const Tensor &t) { return t + 0.0; }

/// The run of CORA.cpp's attack in the deterministic mode against the oracle's: the result, the
/// counts and every descent. Returns the number of descents (the paths it took).
std::size_t aux_check_run(oracle::Random &rnd, const std::string &what, const NeuralNetwork &nn,
                          const NnProperty &p, const NnVerifyOptions &o, const std::string &method,
                          int64_t rounds) {
    // the draws of the attack from the test's generator, recorded
    const int64_t n = p.lo.shape()[1];
    std::vector<Tensor> draws;
    PgdTrace trace;
    trace.draw = [&](std::vector<double> &values, double lo, double hi) {
        for (double &v : values) {
            v = rnd.uniform(lo, hi);
        }
        draws.push_back(Tensor::like(p.lo, values, {int64_t(values.size()) / n, n}));
    };
    NnProblem problem(nn, p, o, nullptr);
    priv_trace_pgd(&trace);
    const AttackResult mine = make_attack(method, o)->run(problem, kInf, rounds);
    priv_trace_pgd(nullptr);
    const lean::NnPgdRun theirs =
        lean::verify_pgd(nn, p, o, method, rounds, problem.attack_batch(), draws);
    // the counterexample, the counts and the draws taken
    test::check(mine.x.empty() == !theirs.found, what + ": a counterexample as in the oracle (" +
                                                     std::to_string(!mine.x.empty()) + ")");
    if (!mine.x.empty() && theirs.found) {
        const auto m = int64_t(mine.y.size());
        oracle::check(what + " x", aux_plain(Tensor::like(p.lo, mine.x, {n})), theirs.x);
        oracle::check(what + " y", aux_plain(Tensor::like(p.lo, mine.y, {m})), theirs.y);
    }
    test::check(mine.iterations == theirs.iterations, what + ": the oracle's iterations");
    test::check(mine.evaluations == theirs.evaluations, what + ": the oracle's evaluations");
    test::check(mine.candidates == theirs.candidates,
                what + ": " + std::to_string(mine.candidates) + " candidates, the oracle's " +
                    std::to_string(theirs.candidates));
    test::check(int64_t(draws.size()) == theirs.drawn, what + ": the oracle took every draw");
    // every descent: the last points, the best points and the best losses
    test::check(trace.x.size() == theirs.descents.size(),
                what + ": " + std::to_string(trace.x.size()) + " descents, the oracle's " +
                    std::to_string(theirs.descents.size()));
    for (std::size_t i = 0; i < std::min(trace.x.size(), theirs.descents.size()); ++i) {
        const lean::NnPgdDescent &d = theirs.descents[i];
        const std::string at = what + " descent " + std::to_string(i);
        oracle::check(at + " x", aux_plain(trace.x[i]), d.x);
        oracle::check(at + " best x", aux_plain(trace.best_x[i]), d.best_x);
        // a best loss of none is CORA.cpp's infinity
        const std::vector<double> loss = trace.best_loss[i].data();
        std::vector<double> set;
        for (std::size_t r = 0; r < loss.size(); ++r) {
            const bool has = r < d.best_set.size() && d.best_set[r];
            test::check(std::isinf(loss[r]) == !has, at + ": a best loss as in the oracle");
            set.push_back(has ? loss[r] : 0.0);
        }
        oracle::check(at + " best loss", aux_plain(Tensor::like(p.lo, set, {int64_t(set.size())})),
                      d.best_loss);
    }
    return trace.x.size();
}

/// Two intervals far apart, a case each, with an unsafe set out of reach, as binary32 numbers.
NnProperty aux_far_apart() {
    NnProperty p;
    p.lo = Tensor::from_data({-1.0, -1.0, 0.875, 0.875}, {2, 2});
    p.hi = Tensor::from_data({-0.875, -0.875, 1.0, 1.0}, {2, 2});
    p.poly_case = {0, 1};
    p.A = Tensor::from_data({1.0, -1.0, 0.0, 1.0, 0.0, -1.0}, {2, 1, 3});
    p.b = Tensor::from_data({-100.0, -100.0}, {2, 1});
    return p;
}

/// Hops over every point of the intervals far apart, several rounds.
NnVerifyOptions aux_hop_options() {
    NnVerifyOptions o = aux_options();
    o.pgd_hops = 4;
    o.pgd_hop_steps = 2;
    o.pgd_hop_keep = 6;
    o.pgd_hop_jumps = {0.2, 0.5};
    return o;
}

/// Every hop starts from points of the intervals of the rows it takes them as (restarts rows per
/// interval, in order); the elite reorders the best points, and their rows must go along.
void aux_hops_keep_rows(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {2, 8, 3}, 0.6);
    const NnProperty p = aux_far_apart();
    const NnVerifyOptions o = aux_hop_options();
    PgdTrace trace;
    NnProblem problem(nn, p, o, nullptr);
    priv_trace_pgd(&trace);
    make_attack("pgd", o)->run(problem, kInf, 2);
    priv_trace_pgd(nullptr);
    test::check(trace.hop_start.size() == 8, "hops: every hop of both rounds ran");
    // each start point in the interval of its row
    bool inside = true;
    for (std::size_t k = 0; k < trace.hop_start.size(); ++k) {
        const std::vector<double> x = trace.hop_start[k].data();
        const std::vector<double> rows = trace.hop_rows[k].data();
        const std::vector<double> lo = p.lo.data(), hi = p.hi.data();
        for (std::size_t j = 0; j < rows.size(); ++j) {
            const auto box = std::size_t(rows[j]) / std::size_t(o.pgd_restarts);
            for (std::size_t i = 0; i < 2; ++i) {
                inside =
                    inside && lo[2 * box + i] <= x[2 * j + i] && x[2 * j + i] <= hi[2 * box + i];
            }
        }
    }
    test::check(inside, "hops: every start point lies in the interval of its row");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // the hops' rows, without the oracle
    {
        oracle::Random rnd(7);
        aux_hops_keep_rows(rnd);
    }
    if (!oracle::available()) {
        return test::finish("verify's attacks against the oracle");
    }
    oracle::run("neuralNetwork.verifyPgd", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        // hops over intervals far apart: the elite reorders the best points across them
        aux_check_run(rnd, "far apart", aux_net(rnd, {2, 8, 3}, 0.6), aux_far_apart(),
                      aux_hop_options(), "pgd", 2);
        const NeuralNetwork small = aux_net(rnd, {2, 8, 8, 3}, 0.6);
        const NeuralNetwork deep = aux_net(rnd, {4, 12, 10, 3}, 0.5);
        // offsets around the least sampled first row: unreachable, barely, reachable
        const NnProperty base = aux_property(rnd, 2, 3, 1, 1, 0.25, 1, 0.0);
        const double least = aux_least_row(rnd, small, base);
        for (const double gap : {-0.2, -0.00004, 0.01}) {
            NnProperty p = base;
            p.b = p.b.full_like(p.b.shape(), least + gap);
            const std::string at = "small " + std::to_string(gap);
            NnVerifyOptions o = aux_options();
            aux_check_run(rnd, at + " pgd", small, p, o, "pgd", 2);
            aux_check_run(rnd, at + " fgsm", small, p, o, "fgsm", 1);
            aux_check_run(rnd, at + " center", small, p, o, "center", 1);
            // momentum, step sizes per restart and a decay at every step
            o.pgd_momentum = 0.75;
            o.pgd_step_sizes = {0.3, 0.1};
            o.pgd_step_decay = 0.9;
            aux_check_run(rnd, at + " momentum", small, p, o, "pgd", 2);
            // hops and the polish, one candidate a step
            o = aux_options();
            o.pgd_hops = 2;
            o.pgd_hop_steps = 3;
            o.pgd_hop_keep = 2;
            o.pgd_hop_jumps = {0.2, 0.5};
            o.pgd_polish_steps = 4;
            o.pgd_polish_keep = 2;
            o.pgd_polish_step = 0.01;
            o.max_candidates = 1;
            aux_check_run(rnd, at + " hops", small, p, o, "pgd", 2);
            // the polish after every second hop, the memory's batch below the restarts
            o.pgd_polish_every = 2;
            o.memory_budget = 1;
            aux_check_run(rnd, at + " batch", small, p, o, "pgd", 1);
        }
        // two cases of two polytopes of two rows each, targeted restarts per polytope
        for (const double offset : {-0.4, 0.3}) {
            const NnProperty p = aux_property(rnd, 4, 3, 2, 2, 0.2, 2, offset);
            NnVerifyOptions o = aux_options();
            aux_check_run(rnd, "deep " + std::to_string(offset), deep, p, o, "pgd", 2);
            o.pgd_targeted = true;
            aux_check_run(rnd, "deep targeted " + std::to_string(offset), deep, p, o, "pgd", 2);
        }
        // a linear network whose least row lies just above zero (within the gate): Adam's polish
        {
            const NeuralNetwork line = aux_net(rnd, {2, 3}, 0.6);
            NnProperty p = aux_property(rnd, 2, 3, 1, 1, 0.25, 1, 0.0);
            const Tensor a = p.A.reshape({1, 3});
            const Tensor g = a.matmul(line.pairs().layers[0].W);
            const Tensor corner = Tensor::where(g.greater(g.zeros_like()), p.lo, p.hi);
            const double lowest = line.evaluate(corner).multiply(a).sum(1).item();
            p.b = p.b.full_like(p.b.shape(), lowest - 5e-5);
            NnVerifyOptions o = aux_options();
            o.pgd_hops = 1;
            o.pgd_hop_steps = 2;
            o.pgd_hop_keep = 2;
            o.pgd_polish_steps = 5;
            o.pgd_polish_keep = 2;
            o.pgd_polish_step = 0.02;
            const std::size_t polished = aux_check_run(rnd, "polish", line, p, o, "pgd", 2);
            test::check(polished > 4, "the polish ran (" + std::to_string(polished) + " descents)");
            o.pgd_polish_every = 2;
            o.pgd_hops = 2;
            aux_check_run(rnd, "polish every second hop", line, p, o, "pgd", 1);
        }
        // many cases of one polytope each: the margins per case
        for (const double offset : {-0.3, 0.2}) {
            const NnProperty p = aux_property(rnd, 2, 2, 3, 1, 0.2, 1, offset);
            const NeuralNetwork two = aux_net(rnd, {2, 6, 2}, 0.7);
            NnVerifyOptions o = aux_options();
            aux_check_run(rnd, "per case " + std::to_string(offset), two, p, o, "pgd", 2);
            o.pgd_targeted = true;
            aux_check_run(rnd, "per case targeted " + std::to_string(offset), two, p, o, "pgd", 1);
            aux_check_run(rnd, "per case center " + std::to_string(offset), two, p, o, "center", 1);
        }
    });
    return test::finish("verify's attacks against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

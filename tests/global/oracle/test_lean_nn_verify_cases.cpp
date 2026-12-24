// test_lean_nn_verify_cases - verify's cases, polytopes and margin against CORALean
//
// The inputs of NeuralNetwork::verify (bounding "conzonotope") that decide a verdict beside the
// bounds themselves, against the oracle's neuralNetwork.verifyZonotack, bit for bit on lean: cases
// of several polytopes that are split, polytopes filled up with rows of an infinite b, ReLU rows
// over errors in the interval center, a margin at a lower bound and one float beside it, hundreds
// of cases in chunks, remembered neuron splits behind an input error, and a run that is out of time
// or out of memory in the first check of the root. An interval whose ends are no binary32 numbers
// is out of the oracle's scope: there the root set holds the interval and its binary32 rounding.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/verify_loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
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

/// The property of case c alone with the polytope {a y <= b}.
NnProperty aux_one_case(const NnProperty &p, int64_t c, const std::vector<double> &a) {
    NnProperty one;
    one.lo = p.lo.slice(0, c, c + 1);
    one.hi = p.hi.slice(0, c, c + 1);
    one.A = Tensor::like(p.lo, a, {1, 1, int64_t(a.size())});
    one.b = Tensor::like(p.lo, {0.0}, {1, 1});
    one.poly_case = {0};
    return one;
}

/// The run of verify and its record.
NnVerifyResult aux_traced(const NeuralNetwork &nn, const NnProperty &p, const NnVerifyOptions &o,
                          ZonotackTrace &trace) {
    priv_trace_zonotack(&trace);
    NnVerifyResult r = nn.verify(p, 1e6, o);
    priv_trace_zonotack(nullptr);
    return r;
}

/// Two cases of the two polytopes y_0 - y_1 <= b and y_0 - y_2 <= b each, `gap` around their least
/// sampled values: sets of both cases are split, with one and with two polytopes left.
void aux_check_polytopes(oracle::Random &rnd, const NeuralNetwork &nn, double gap) {
    NnProperty p = aux_property(rnd, 2, 3, 2, 0.25, 1, 0.0);
    std::vector<double> A, b;
    p.poly_case.clear();
    for (int64_t c = 0; c < 2; ++c) {
        for (std::size_t j = 1; j < 3; ++j) {
            std::vector<double> row = {1.0, 0.0, 0.0};
            row[j] = -1.0;
            b.push_back(aux_least_row(rnd, nn, aux_one_case(p, c, row)) + gap);
            A.insert(A.end(), row.begin(), row.end());
            p.poly_case.push_back(c);
        }
    }
    p.A = Tensor::like(p.lo, A, {4, 1, 3});
    p.b = Tensor::like(p.lo, b, {4, 1});
    aux_check_run("two polytopes per case " + std::to_string(gap), nn, p, aux_options());
}

/// Two cases with polytopes of one and two rows, the shorter ones filled up with a row of an
/// infinite b: the row excludes nothing, bounds no child and gives no candidate.
void aux_check_filled(oracle::Random &rnd, const NeuralNetwork &nn, double gap) {
    NnProperty p = aux_property(rnd, 2, 3, 2, 0.25, 1, 0.0);
    std::vector<double> A, b;
    p.poly_case.clear();
    for (int64_t c = 0; c < 2; ++c) {
        for (std::size_t j = 1; j < 3; ++j) {
            std::vector<double> row = {1.0, 0.0, 0.0}, other = {0.0, 1.0, -1.0};
            row[j] = -1.0;
            b.push_back(aux_least_row(rnd, nn, aux_one_case(p, c, row)) + gap);
            // the second row: always, for the filled polytopes, or often true
            b.push_back(j == 1 ? kInf : 0.1);
            A.insert(A.end(), row.begin(), row.end());
            A.insert(A.end(), other.begin(), other.end());
            p.poly_case.push_back(c);
        }
    }
    p.A = Tensor::like(p.lo, A, {4, 2, 3});
    p.b = Tensor::like(p.lo, b, {4, 2});
    // the oracle takes as many rows of each: there the first one stands twice
    NnProperty twice = p;
    for (std::size_t q = 0; q < 4; q += 2) {
        std::copy_n(A.begin() + std::ptrdiff_t(6 * q), 3, A.begin() + std::ptrdiff_t(6 * q + 3));
        b[2 * q + 1] = b[2 * q];
    }
    twice.A = Tensor::like(p.lo, A, {4, 2, 3});
    twice.b = Tensor::like(p.lo, b, {4, 2});
    aux_check_run("polytopes filled up " + std::to_string(gap), nn, p, aux_options(), nullptr,
                  false, &twice);
}

/// A set whose center is unsafe while the point of its row is not, y = |x| near 0: the row that
/// fills up the polytope proposes no point, so the batches find no counterexample.
void aux_check_filled_point() {
    const NeuralNetwork nn(
        cora::nn::detail::Pairs{},
        {{Tensor({{1.0}, {-1.0}}), Tensor::zeros({2})}, {Tensor({{1.0, 1.0}}), Tensor::zeros({1})}},
        {Activation::relu, Activation::identity});
    NnProperty p;
    p.lo = Tensor({{-1.0}});
    p.hi = Tensor({{1.25}});
    p.poly_case = {0, 0};
    // y <= 0.15 alone, and a polytope of two rows that is never reached
    p.A = Tensor::from_data({1.0, 0.0, 1.0, 1.0}, {2, 2, 1});
    p.b = Tensor({{0.15, kInf}, {-1.0, -2.0}});
    NnProperty twice = p;
    twice.A = Tensor::ones({2, 2, 1});
    twice.b = Tensor({{0.15, 0.15}, {-1.0, -2.0}});
    aux_check_run("a filled polytope's point", nn, p, aux_options(), nullptr, false, &twice);
}

/// The children of several polytopes: some are done after a pass, the others go on with theirs.
void aux_check_done(oracle::Random &rnd, const NeuralNetwork &nn, double move) {
    NnProperty p = aux_property(rnd, 2, 3, 1, 0.25, 1, 0.0);
    std::vector<double> A, b;
    p.poly_case.clear();
    for (std::size_t j = 1; j < 3; ++j) {
        std::vector<double> row = {1.0, 0.0, 0.0};
        row[j] = -1.0;
        b.push_back(aux_least_row(rnd, nn, aux_one_case(p, 0, row)) - (j == 1 ? 3.0 : 0.02));
        A.insert(A.end(), row.begin(), row.end());
        p.poly_case.push_back(0);
    }
    p.A = Tensor::like(p.lo, A, {2, 1, 3});
    p.b = Tensor::like(p.lo, b, {2, 1});
    NnVerifyOptions o = aux_options();
    o.refinement_max_iter = 6;
    o.refinement_min_move = move;
    aux_check_run("children done at " + std::to_string(move), nn, p, o);
}

/// ReLU rows and children where the errors of most neurons stay in the interval center; `gens`
/// below 3: the input's rest too, so that the rows hold the center's radius on both sides.
void aux_check_centers(oracle::Random &rnd, double errors, double gens, double w) {
    const NeuralNetwork nn = aux_net(rnd, {3, 8, 8, 3}, 0.6);
    NnProperty p = aux_property(rnd, 3, 3, 1, w, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.05);
    for (const double rows : {0.0, 6.0, kInf}) {
        NnVerifyOptions o = aux_options();
        o.num_approx_err = errors;
        o.num_relu_constraints = rows;
        if (gens < 3) {
            o.num_init_gens = gens;
            o.alpha_method = "crown";
            o.input_split_heuristic = o.input_generator_heuristic = "zono-norm-gradient";
        }
        aux_check_run("errors " + std::to_string(errors) + ", generators " + std::to_string(gens) +
                          ", ReLU rows " + std::to_string(rows),
                      nn, p, o);
    }
}

/// The margin at the root's lower bound, one float below and above it. Without a refinement the
/// children are the root again, so the sets below it lie at the margin as well.
void aux_check_margin(const NeuralNetwork &nn, NnProperty p, double offset) {
    p.b = p.b.full_like(p.b.shape(), offset);
    NnVerifyOptions o = aux_options();
    ZonotackTrace trace;
    aux_traced(nn, p, o, trace);
    const double at = trace.lower[0].data()[0];
    test::check(at > 0, "the margin's edge: a lower bound above zero");
    for (const double margin : {std::nextafter(at, -kInf), at, std::nextafter(at, kInf)}) {
        o.verified_margin = margin;
        o.refinement_max_iter = 3;
        aux_check_run("a margin at the lower bound", nn, p, o);
        o.refinement_max_iter = 1;
        aux_check_run("a margin at the lower bound of the children", nn, p, o);
    }
}

/// 300 cases of one polytope, 256 rows a chunk, against the oracle's run on all cases at once: all
/// safe by far, or `open` on a wide interval, barely safe, which one batch leaves open.
void aux_check_chunks(oracle::Random &rnd, const NeuralNetwork &nn, int64_t open) {
    const std::string what = "chunks, open case " + std::to_string(open);
    NnProperty p = aux_property(rnd, 2, 3, 300, 1.0 / 1024, 1, 0.0);
    std::vector<double> b = nn.evaluate(p.lo).multiply(p.A.squeeze(1)).sum(1).data();
    for (double &v : b) {
        v -= 0.1;
    }
    if (open >= 0) {
        std::vector<double> lo = p.lo.data(), hi = p.hi.data();
        for (std::size_t i = std::size_t(2 * open); i < std::size_t(2 * open + 2); ++i) {
            lo[i] -= 0.25;
            hi[i] += 0.25;
        }
        p.lo = aux_binary32(Tensor::like(p.lo, lo, p.lo.shape()));
        p.hi = aux_binary32(Tensor::like(p.hi, hi, p.hi.shape()));
        const std::vector<double> row = p.A.slice(0, open, open + 1).data();
        b[std::size_t(open)] = aux_least_row(rnd, nn, aux_one_case(p, open, row)) - 0.02;
    }
    p.b = Tensor::like(p.lo, b, {300, 1});
    // one batch per chunk; the oracle stops with the chunk that stays open
    NnVerifyOptions o = aux_options(), theirs_o = o;
    o.mini_batch_size = theirs_o.mini_batch_size = 256;
    o.max_verif_iter = 1;
    theirs_o.max_verif_iter = open >= 0 && open < 256 ? 1 : 2;
    ZonotackTrace trace;
    const NnVerifyResult mine = aux_traced(nn, p, o, trace);
    const lean::NnVerifyRun theirs = lean::verify_zonotack(nn, p, theirs_o, &trace.choices);
    test::check(mine.status == (open < 0 ? "unsat" : "unknown") && mine.status == theirs.status,
                what + ": the verdict " + mine.status + " is the oracle's " + theirs.status);
    test::check(trace.x.size() == theirs.batches.size(), what + ": the oracle's batches");
    // each chunk's sets; its polytopes are those of its own cases
    std::size_t first = 0;
    for (std::size_t i = 0; i < std::min(trace.x.size(), theirs.batches.size()); ++i) {
        const std::vector<lean::NnVerifySet> &sets = theirs.batches[i];
        const std::size_t P = std::size_t(trace.lower[i].shape()[1]);
        const std::vector<double> x = trace.x[i].data(), r = trace.r[i].data(),
                                  c = trace.cases[i].data(), lower = trace.lower[i].data(),
                                  excluded = trace.excluded[i].data();
        bool same = c.size() == sets.size();
        for (std::size_t j = 0; j < c.size() && same; ++j) {
            const std::vector<double> xs = sets[j].x.data(), rs = sets[j].r.data();
            const std::size_t at = j * P + std::size_t(c[j]), k = std::size_t(sets[j].box_case);
            const double low = sets[j].lower.data()[k];
            same = first + std::size_t(c[j]) == k && lower[at] == low &&
                   (excluded[at] > 0) == (low > o.verified_margin) &&
                   std::equal(xs.begin(), xs.end(), x.begin() + std::ptrdiff_t(2 * j)) &&
                   std::equal(rs.begin(), rs.end(), r.begin() + std::ptrdiff_t(2 * j));
        }
        test::check(same, what + ": the oracle's sets of batch " + std::to_string(i));
        first += P;
    }
}

/// Neuron splits that the children remember, where the input keeps an error: their rows are raised.
void aux_check_remembered(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {4, 10, 10, 3}, 0.6);
    NnProperty p = aux_property(rnd, 4, 3, 1, 0.3, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.2);
    NnVerifyOptions o = aux_options();
    o.neuron_split_heuristic = "least-unstable";
    o.input_split_heuristic = o.input_generator_heuristic = "zono-norm-gradient";
    o.num_neuron_splits = 1;
    o.num_dimensions = 0;
    o.num_init_gens = 2;
    o.remember_point_splits_only = false;
    aux_check_run("remembered neuron splits behind an input error", nn, p, o);
}

/// An interval beside the binary32 numbers: the root set holds it and its rounding to binary32.
void aux_check_not_binary32(const NeuralNetwork &nn, const NnProperty &base, double by) {
    NnProperty p = base;
    p.lo = base.lo + by;
    p.hi = base.hi + by;
    ZonotackTrace trace;
    aux_traced(nn, p, aux_options(), trace);
    const Tensor lo = trace.x[0] - trace.r[0], hi = trace.x[0] + trace.r[0];
    const auto holds = [&](const Tensor &l, const Tensor &u) {
        return lo.less_equal(l).min().item() > 0 && hi.greater_equal(u).min().item() > 0;
    };
    test::check(holds(p.lo, p.hi), "the root holds the interval");
    test::check(holds(aux_binary32(p.lo), aux_binary32(p.hi)),
                "the root holds the interval's rounding to binary32");
}

/// No time, and no memory in the first check of the root: no proof, the search goes on.
void aux_check_cut(const NeuralNetwork &nn, NnProperty p, double offset) {
    p.b = p.b.full_like(p.b.shape(), offset);
    NnVerifyOptions o = aux_options();
    test::check(nn.verify(p, 0.0, o).status == "unknown", "no time: the verdict stays open");
    // at one set a batch, the root check fails and leaves the rest as without it
    o.mini_batch_size = 1;
    o.falsification_order = "attack-first";
    o.max_verif_iter = 1;
    const NnVerifyOptions theirs = o;
    o.root_check_first = true;
    priv_inject_oom("zonotack_batch", 0, 1);
    aux_check_run("the root check out of memory", nn, p, o, &theirs);
    priv_inject_oom("zonotack_batch", 0, 0);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        const NeuralNetwork nn = aux_net(rnd, {2, 8, 8, 3}, 0.6);
        const NnProperty base = aux_property(rnd, 2, 3, 1, 0.25, 1, 0.0);
        const double least = aux_least_row(rnd, nn, base);
        for (const double gap : {-0.05, -0.004}) {
            aux_check_polytopes(rnd, nn, gap);
        }
        for (const double gap : {-0.05, -0.004, 0.01}) {
            aux_check_filled(rnd, nn, gap);
        }
        aux_check_filled_point();
        for (const double move : {0.0, 0.05, 0.3}) {
            aux_check_done(rnd, nn, move);
        }
        // the errors in the center, and the search's other choices
        for (const double errors : {0.0, 2.0}) {
            aux_check_centers(rnd, errors, kInf, 0.3);
        }
        aux_check_margin(nn, base, least - 2.0);
        for (const int64_t open : {-1, 3, 290}) {
            aux_check_chunks(rnd, nn, open);
        }
        aux_check_remembered(rnd);
        for (const double by : {1e-10, -1e-10}) {
            aux_check_not_binary32(nn, base, by);
        }
        aux_check_cut(nn, base, least - 0.004);
    });
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            for (int trial = 0; trial < 10; ++trial) {
                aux_check_centers(rnd, 16, 2, 0.8);
            }
        }
    });
    return test::finish("verify's cases, polytopes and margin against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

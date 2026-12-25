// test_lean_nn_verify_problem - what verify makes of a property, against CORALean
//
// Bit for bit against the oracle: the boxes of the bounds and of the search for boxes whose ends
// are no binary32 numbers, also so narrow that they hold none, the chunks of many cases
// (neuralNetwork.verifyCases) and the default check of a counterexample
// (neuralNetwork.isCounterexample), also at points that the search dtype rounds out of the box, in
// the box of another case, and outside; the points of many cases at once, clamped into their
// boxes, and the order in which they are asked at any memory. A chunk's problem holds its cases'
// boxes and polytopes.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's verify takes the tensors of one interval as arguments
// ORACLE: coracpp/neuralNetwork/verify_problem
// ORACLE: coracpp/neuralNetwork/verify_case_chunks
// ORACLE: coracpp/neuralNetwork/verify_points

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn_graph_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A ReLU network of n inputs and m outputs.
NeuralNetwork aux_network(oracle::Random &rnd, int64_t n, int64_t m) {
    return NeuralNetwork(
        {{rnd.matrix(6, n), rnd.point(6) * 0.3}, ReLU(), {rnd.matrix(m, 6), rnd.point(m) * 0.3}});
}

/// C boxes of n values: wide ones, ones narrower than the gap of two binary32 numbers, and points.
NnProperty aux_boxes(oracle::Random &rnd, int64_t C, int64_t n, int64_t m, int64_t K,
                     const std::vector<int64_t> &cases) {
    NnProperty p;
    std::vector<double> lo = rnd.matrix(C, n).data(), hi = lo;
    const std::vector<double> width = rnd.matrix(C, n).data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        const double scale = i % 4 == 0 ? 0.0 : i % 4 == 1 ? 1e-9 : 0.5;
        hi[i] = lo[i] + std::abs(width[i]) * scale;
    }
    const auto P = int64_t(cases.size());
    p.lo = Tensor::from_data(lo, {C, n});
    p.hi = Tensor::from_data(hi, {C, n});
    p.A = rnd.matrix(P * K, m).reshape({P, K, m});
    p.b = rnd.matrix(P, K) * 0.5;
    p.poly_case = cases;
    return p;
}

/// The boxes of the bounds and of the search.
void aux_check_boxes(oracle::Random &rnd) {
    for (const auto &[C, n] : std::vector<std::pair<int64_t, int64_t>>{{1, 5}, {3, 8}, {20, 4}}) {
        std::vector<int64_t> cases;
        cases.reserve(std::size_t(C));
        for (int64_t c = 0; c < C; ++c) {
            cases.push_back(c);
        }
        const NeuralNetwork nn = aux_network(rnd, n, 2);
        const NnProperty p = aux_boxes(rnd, C, n, 2, 1, cases);
        const NnProblem problem(nn, p, NnVerifyOptions(), nullptr);
        const lean::NnCases want = lean::verify_cases(p.lo, p.hi, 1, cases, 1000);
        oracle::check("lower ends of the bounds", problem.outer_lo, want.lo);
        oracle::check("upper ends of the bounds", problem.outer_hi, want.hi);
        oracle::check("lower ends of the search", problem.lo, want.search_lo);
        oracle::check("upper ends of the search", problem.hi, want.search_hi);
    }
}

/// The chunks of many cases of 0 to 2 polytopes, and each chunk's boxes and polytopes.
void aux_check_chunks(oracle::Random &rnd) {
    const int64_t C = 60, n = 2, m = 2;
    for (const int64_t K : {1, 3}) {
        // 1. the polytopes, not in the order of their cases
        std::vector<int64_t> cases;
        for (int64_t c = 0; c < C; ++c) {
            if (c % 7 != 3) {
                cases.push_back((c * 17) % C);
            }
            if (c % 5 == 0) {
                cases.push_back(c);
            }
        }
        const NeuralNetwork nn = aux_network(rnd, n, m);
        const NnProperty p = aux_boxes(rnd, C, n, m, K, cases);
        const NnProblem problem(nn, p, NnVerifyOptions(), nullptr);
        // 2. at most max_rows rows a chunk; one that no case fits holds a case each
        for (const int64_t max_rows : {int64_t(1), 4 * K, 4 * K + 1, 25 * K, 10000 * K}) {
            const lean::NnCases want = lean::verify_cases(p.lo, p.hi, K, cases, max_rows);
            const std::vector<std::vector<int64_t>> mine = problem.case_chunks(max_rows);
            // none stands for all the cases at once
            test::check(mine.empty() ? want.chunks.size() == 1 : mine == want.chunks,
                        "the chunks of at most " + std::to_string(max_rows) + " rows");
            for (const std::vector<int64_t> &chunk : mine) {
                const NnProblem part = problem.subproblem(chunk);
                std::vector<int64_t> polytopes, renumbered;
                for (std::size_t j = 0; j < chunk.size(); ++j) {
                    for (std::size_t q = 0; q < cases.size(); ++q) {
                        if (cases[q] == chunk[j]) {
                            polytopes.push_back(int64_t(q));
                            renumbered.push_back(int64_t(j));
                        }
                    }
                }
                oracle::check("a chunk's lower ends", part.outer_lo,
                              lean::Tensor(want.lo.gather().take(chunk, 0)));
                oracle::check("a chunk's upper ends", part.outer_hi,
                              lean::Tensor(want.hi.gather().take(chunk, 0)));
                const auto P = int64_t(polytopes.size());
                test::check(part.property().poly_case == renumbered &&
                                part.A.shape() == Shape{P, K, m} &&
                                part.A.data() == p.A.take(polytopes, 0).data() &&
                                part.b.data() == p.b.take(polytopes, 0).data(),
                            "a chunk's polytopes are its cases'");
            }
        }
    }
}

/// The default check at points in the boxes, rounded to binary32, and outside.
void aux_check_confirm(oracle::Random &rnd) {
    const int64_t C = 3, n = 3, m = 2, K = 2;
    const std::vector<int64_t> cases{2, 0, 1, 0};
    const auto P = int64_t(cases.size());
    int64_t found = 0, none = 0;
    for (int64_t trial = 0; trial < 40; ++trial) {
        // 1. a property, and the check of the problem
        const NeuralNetwork nn = aux_network(rnd, n, m);
        const NnProperty p = aux_boxes(rnd, C, n, m, K, cases);
        NnProblem problem(nn, p, NnVerifyOptions(), nullptr);
        const std::vector<lean::NnGraphLayer> graph =
            aux_graph(nn, std::vector<bool>(nn.pairs().layers.size(), false));
        const auto oracle_says = [&](const std::vector<double> &x, const std::vector<int64_t> &of) {
            return lean::is_counterexample(graph, Tensor::from_data(x, {n}), p.lo, p.hi,
                                           p.A.reshape({P * K, m}), p.b.reshape({P * K, 1}), K, of);
        };
        // 2. points of the first two boxes, at the ends and between, and one far outside
        const std::vector<double> lo = p.lo.data(), hi = p.hi.data();
        for (const int64_t c : {0, 1}) {
            for (const double t : {0.0, 0.3, 1.0, 5.0}) {
                std::vector<double> x;
                for (int64_t i = 0; i < n; ++i) {
                    const auto at = std::size_t(c * n + i);
                    x.push_back(lo[at] + t * (hi[at] - lo[at]) + (t > 1.0 ? 1.0 : 0.0));
                }
                const std::optional<std::vector<double>> y =
                    problem.confirm(Tensor::from_data(x, {n}));
                // 3. a confirmed point is the oracle's counterexample, with the network's output
                if (y) {
                    ++found;
                    test::check(oracle_says(problem.confirmed, cases),
                                "a confirmed point is a counterexample");
                    const lean::Interval box =
                        lean::evaluate_point(graph, Tensor::from_data(problem.confirmed, {n}));
                    oracle::check("the output", Tensor::from_data(*y, {m, 1}), box.sup());
                    continue;
                }
                // 4. else none: moved into each box whose rounded ends hold it, it is still safe
                ++none;
                for (int64_t k = 0; k < C; ++k) {
                    std::vector<double> moved;
                    bool near = true;
                    for (int64_t i = 0; i < n; ++i) {
                        const auto at = std::size_t(k * n + i);
                        const double v = float(x[std::size_t(i)]);
                        near = near && v >= double(float(lo[at])) && v <= double(float(hi[at]));
                        moved.push_back(std::min(std::max(v, lo[at]), hi[at]));
                    }
                    test::check(!near || !oracle_says(moved, cases),
                                "no counterexample is left out");
                }
            }
        }
    }
    test::check(found > 10 && none > 10, "both answers of the check occur");
}

/// Points of many cases of one and two polytopes at once: found is the first in the order of the
/// losses that the oracle's check takes, at the loss zero too, each clamped into its case's box.
void aux_check_points(oracle::Random &rnd) {
    const int64_t C = 12, n = 2, m = 2;
    // cases of one polytope and of two, the first polytope of case 0
    std::vector<int64_t> cases;
    for (int64_t c = 0; c < C; ++c) {
        cases.push_back(c);
        if (c % 3 == 1) {
            cases.push_back(c);
        }
    }
    const auto P = int64_t(cases.size());
    NnVerifyOptions o;
    o.dtype = DType::float64;
    const NeuralNetwork nn = aux_network(rnd, n, m);
    const std::vector<lean::NnGraphLayer> graph =
        aux_graph(nn, std::vector<bool>(nn.pairs().layers.size(), false));
    NnProperty p;
    // corners on a grid of 2^-10, which binary32 holds: the check rounds a point to it
    std::vector<double> corner = rnd.matrix(C, n).data();
    for (double &v : corner) {
        v = std::round(v * 1024.0) / 1024.0;
    }
    p.lo = Tensor::from_data(corner, {C, n});
    p.hi = p.lo + 1.0;
    p.poly_case = cases;
    // one upper corner per case, given beside the box: only the clamped point is in it
    const Tensor beside = p.hi + rnd.matrix(C, n).abs();
    const std::vector<double> y = nn.evaluate(p.hi).data();
    std::vector<double> A;
    for (int64_t q = 0; q < P; ++q) {
        A.insert(A.end(), {q % 2 == 0 ? 1.0 : 0.0, q % 2 == 0 ? 0.0 : 1.0});
    }
    p.A = Tensor::like(p.lo, A, {P, 1, m});
    const Tensor index = p.lo.arange_like(C);
    // a point on the boundary on lean only: torch rounds one point and a batch differently
    std::vector<double> gaps = {0.25, -0.25};
    if (oracle::pass() == "lean") {
        gaps.push_back(0.0);
    }
    // each polytope alone at the loss `gap`, the others far from reached
    for (int64_t q = 0; q < P; ++q) {
        for (const double gap : gaps) {
            std::vector<double> b;
            for (int64_t s = 0; s < P; ++s) {
                const double at = y[std::size_t(2 * cases[std::size_t(s)] + s % 2)];
                b.push_back(s == q ? at + gap : at - 50.0);
            }
            p.b = Tensor::like(p.lo, b, {P, 1});
            NnProblem problem(nn, p, o, nullptr);
            AttackResult found;
            const bool hit = priv_check_points(problem, beside, index, found);
            const std::string what = "polytope " + std::to_string(q) + " at " + std::to_string(gap);
            // the oracle's answer at the same corner, clamped into the box of its case
            const int64_t c = cases[std::size_t(q)];
            const bool wanted =
                lean::is_counterexample(graph, p.hi.slice(0, c, c + 1).squeeze(0), p.lo, p.hi,
                                        p.A.reshape({P, m}), p.b.reshape({P, 1}), 1, cases);
            test::check(wanted == (gap >= 0.0) && hit == wanted, what + ": the oracle's answer");
            test::check(found.candidates == (hit ? 1 : 0), what + ": no other candidate");
            test::check(!hit || found.x == p.hi.slice(0, c, c + 1).data(),
                        what + ": the point clamped into its box");
        }
    }
}

/// Points that the memory evaluates at once, some at a time or one by one: the least losses of all
/// of them are asked in the same order, equal ones as given (also in two chunks), at most
/// max_candidates of the call. Past the deadline only the evaluated ones are.
void aux_check_budgets() {
    // y = |x_1| for the first input alone, exact at its quarters; the loss is y - 1/2
    const NeuralNetwork nn(
        {{Tensor({{1, 0}, {-1, 0}}), Tensor({0, 0})}, ReLU(), {Tensor({{1, 1}}), Tensor({0})}});
    NnProperty p;
    p.lo = Tensor({{-1, -1}});
    p.hi = Tensor({{1, 1}});
    p.poly_case = {0};
    p.A = Tensor({{1}}).reshape({1, 1, 1});
    p.b = Tensor({{0.5}});
    // the second input numbers the points; 1 and 6 have the least loss, then 2, 5 and 9
    const std::vector<double> first{0.5, 0, 0.25, 1, 0.75, -0.25, 0, -1, -0.5, 0.25};
    const auto S = int64_t(first.size());
    std::vector<double> points;
    for (int64_t i = 0; i < S; ++i) {
        points.insert(points.end(), {first[std::size_t(i)], double(i) / 16.0});
    }
    const Tensor x = Tensor::like(p.lo, points, {S, 2});
    using Rows = std::vector<int64_t>;
    // the points asked and the one found when `takes` is the first that passes (-1: none does)
    const auto run = [&](int64_t rows, int64_t max, int64_t takes, double deadline, Rows &asked) {
        NnVerifyOptions o;
        o.max_candidates = max;
        const auto confirm =
            [&](const std::vector<double> &at) -> std::optional<std::vector<double>> {
            asked.push_back(std::llround(at[1] * 16.0));
            return asked.back() == takes ? std::optional(std::vector<double>{std::abs(at[0])})
                                         : std::nullopt;
        };
        NnProblem problem(nn, p, o, confirm);
        // the memory of `rows` points at once
        problem.batch_memory_budget = 1;
        while (problem.attack_batch() < 4 * rows) {
            problem.batch_memory_budget *= 2;
        }
        while (problem.attack_batch() / 4 > rows) {
            problem.batch_memory_budget -= 8;
        }
        // the answer and its point
        problem.deadline = deadline;
        AttackResult found;
        const bool hit = priv_check_points(problem, x, p.lo.zeros_like({S}), found);
        test::check(hit == (takes >= 0 && !asked.empty() && asked.back() == takes) &&
                        found.candidates == int64_t(asked.size()),
                    "the point that passes is found");
        test::check(!hit || (found.x == std::vector<double>{first[std::size_t(takes)],
                                                            double(takes) / 16.0} &&
                             found.y == std::vector<double>{std::abs(first[std::size_t(takes)])}),
                    "its input and its output");
    };
    const double late = 0.0, never = std::numeric_limits<double>::infinity();
    for (const int64_t rows : {S, int64_t(4), int64_t(3), int64_t(1)}) {
        const std::string what = ", " + std::to_string(rows) + " points at once";
        Rows all, some, one, stopped;
        run(rows, 100, -1, never, all);
        test::check(all == Rows{1, 6, 2, 5, 9, 0, 8}, "every point of a loss at most zero" + what);
        run(rows, 3, -1, never, some);
        test::check(some == Rows{1, 6, 2}, "max_candidates points of the call" + what);
        run(rows, 100, 6, never, one);
        test::check(one == Rows{1, 6}, "none after the point that passes" + what);
        // the deadline: the first chunk alone is evaluated
        run(rows, 100, -1, late, stopped);
        test::check(stopped == (rows == S   ? all
                                : rows == 4 ? Rows{1, 2, 0}
                                : rows == 3 ? Rows{1, 2, 0}
                                            : Rows{0}),
                    "the evaluated points past the deadline" + what);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neuralNetwork.verifyCases")) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyCases", [](oracle::Random &rnd) {
        aux_check_boxes(rnd);
        aux_check_chunks(rnd);
    });
    oracle::run("neuralNetwork.isCounterexample", [](oracle::Random &rnd) {
        aux_check_confirm(rnd);
        aux_check_points(rnd);
        aux_check_budgets();
    });
    return test::finish("verify's problem against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

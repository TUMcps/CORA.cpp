// test_linear_sys_verify_pass_memory - the memory limit of a pass of verify (support function)
//
// A pass keeps numbers per step, halfspace and state, so a tight specification may need more than a
// machine has. The estimate is checked on hand-computed sizes, up to those that no 64-bit integer
// holds. Then verify on 50 undamped oscillators (100 states) against 50000 halfspaces: the first
// pass of 128 steps would take more than the limit, so the run ends at once as unknown, with a
// warning, by both loops, on eigen and on lean. With 20 of the halfspaces it is verified, and a
// tight case of two states is falsified by a pass of 16384 steps.

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no limit
// PROPERTY: coracpp/linearSys/verify_pass_memory

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify_pass_memory.h"
#include "testing.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The estimate of known sizes, and of sizes whose product overflows.
void the_estimate() {
    // 8 bytes for 101 time points of 2 rows of 3 * 5 + 2 * 7 + 24 numbers, and 32 per time point
    check(priv_verify_pass_bytes(100, 2, 5, 7) == std::uint64_t{8} * 101 * (2 * 53 + 32),
          "the bytes of a small pass");
    // more steps, halfspaces, states or columns need more
    const std::uint64_t base = priv_verify_pass_bytes(1000, 3, 10, 4);
    check(priv_verify_pass_bytes(1001, 3, 10, 4) > base, "more steps");
    check(priv_verify_pass_bytes(1000, 4, 10, 4) > base, "more halfspaces");
    check(priv_verify_pass_bytes(1000, 3, 11, 4) > base, "more states");
    check(priv_verify_pass_bytes(1000, 3, 10, 5) > base, "more columns");
    // above 2^32 it is exact; above 2^64 it stays the largest number instead of wrapping around
    check(priv_verify_pass_bytes(7812500, 1, 100, 6) == std::uint64_t{8} * 7812501 * 368,
          "a pass above 2^32 bytes");
    check(priv_verify_pass_bytes(7812500, 1, 100, 6) > kPassBytes, "it exceeds the limit");
    const std::int64_t most = std::numeric_limits<std::int64_t>::max();
    const std::uint64_t top = std::numeric_limits<std::uint64_t>::max();
    check(priv_verify_pass_bytes(2147483647, 1 << 20, 1 << 20, 1) == top, "a product above 2^64");
    check(priv_verify_pass_bytes(1, 1, most, most) == top, "a sum above 2^64");
}

/// Random sizes: the estimate is the formula of the hand-computed cases, and grows with the steps.
void the_estimate_of_random_sizes() {
    Rng rng(61);
    bool good = true;
    for (int trial = 0; trial < 100; ++trial) {
        const auto draw = [&] { return static_cast<std::int64_t>(rng.uniform(1.0, 1000.0)); };
        const std::int64_t N = draw(), S = draw(), n = draw(), columns = draw();
        const auto expected = std::uint64_t(8) * std::uint64_t(N + 1) *
                              std::uint64_t(S * (3 * n + 2 * columns + 24) + 32);
        good = good && priv_verify_pass_bytes(N, S, n, columns) == expected &&
               priv_verify_pass_bytes(N + 1, S, n, columns) > expected;
    }
    check(good, "the estimate of random sizes");
}

/// The result of a run, its warnings and the time it took.
struct Outcome {
    VerifyResult result;
    std::string warnings;
    double seconds = 0;
};

/// x_i' = x_{i+1}, x_{i+1}' = -x_i for every pair from the point (1, 0, 0, ...), whose last state
/// grows by `rate` instead, against `rows` halfspaces x_j <= 1.01 until t = 10.
Outcome aux_oscillators(std::int64_t n, std::int64_t rows, double rate) {
    std::vector<double> a(std::size_t(n * n), 0.0), x0(std::size_t(n), 0.0);
    for (std::int64_t i = 0; i + 1 < n; i += 2) {
        a[std::size_t(i * n + i + 1)] = 1;
        a[std::size_t((i + 1) * n + i)] = -1;
    }
    a[std::size_t(n * n - 1)] = rate;
    x0[0] = 1;
    // the halfspaces, one safe set
    std::vector<double> h(std::size_t(rows * n), 0.0);
    for (std::int64_t r = 0; r < rows; ++r) {
        h[std::size_t(r * n + r % (n - 2))] = 1;
    }
    const Polytope safe(Tensor::from_data(h, {rows, n}), Tensor::ones({rows}) * 1.01);
    const LinearSys sys(Tensor::from_data(a, {n, n}), Tensor::zeros({n, 1}));
    const ReachProblem<> problem{Zonotope(Tensor::from_data(x0, {n}), Tensor::zeros({0, n})),
                                 Zonotope(Tensor::zeros({1}), Tensor::zeros({0, 1})), 10.0};
    // the run
    Outcome out;
    const WarningHandler before =
        set_warning_handler([&](const Message &m) { out.warnings += m.text; });
    const auto start = std::chrono::steady_clock::now();
    out.result =
        sys.verify(problem, {Specification::safe_set(safe)}, alg::ReachAvoidSupportFunction{});
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    set_warning_handler(before);
    return out;
}

/// Above the limit: unknown at once, with a warning that says why and what helps. Below it the same
/// system has its verdict.
void a_pass_above_the_limit(const std::string &backend) {
    const BackendScope scope(backend);
    // both by the certified loop; the small case at rate 800 by the second one, not on lean
    for (const double rate : {0.0, 800.0}) {
        if (rate > 0 && backend == "lean") {
            continue;
        }
        const std::string at = backend + ", rate " + std::to_string(int(rate)) + ": ";
        const Outcome big = aux_oscillators(100, 50000, rate);
        check(!big.result.verified && !big.result.falsification && !big.result.decided_by,
              at + "unknown above the limit");
        check(big.warnings.find("8 GiB of memory") != std::string::npos &&
                  big.warnings.find("a shorter time horizon") != std::string::npos,
              at + "the warning: " + big.warnings);
        // at rate 800 the series of the first step size, 10 / 128, does not converge
        check(big.result.iterations == (rate > 0 ? 2 : 1) && big.seconds < 60,
              at + "it ends in the first pass that has its matrices");
        const Outcome small = aux_oscillators(100, 20, rate);
        check(small.result.verified && small.warnings.empty(), at + "verified below the limit");
    }
}

/// A long pass below the limit runs: x' = x + y, y' = x + y grows to e^{2 T}, above the bound at
/// the end only.
void a_long_pass_below_the_limit() {
    const BackendScope lean("lean");
    const double t_final = 0.9;
    const LinearSys sys(Tensor({{1.0, 1.0}, {1.0, 1.0}}), Tensor({{0.0}, {0.0}}));
    const Polytope safe(Tensor({{1.0, 0.0}}), Tensor({std::exp(2 * t_final) * (1 - 1e-4)}));
    const VerifyResult r =
        sys.verify({Zonotope(Tensor({1.0, 1.0}), Tensor::zeros({0, 2})),
                    Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})), t_final},
                   {Specification::safe_set(safe)}, alg::ReachAvoidSupportFunction{.steps = 16384});
    check(r.falsification.has_value(), "a tight case is falsified");
    check(r.num_steps == 16384, "by a long pass: " + std::to_string(r.num_steps));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_estimate();
    the_estimate_of_random_sizes();
    a_pass_above_the_limit("eigen");
    a_pass_above_the_limit("lean");
    a_long_pass_below_the_limit();
    return test::finish("linear_sys verify pass memory");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

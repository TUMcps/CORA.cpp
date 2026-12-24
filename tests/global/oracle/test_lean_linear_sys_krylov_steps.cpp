// test_lean_linear_sys_krylov_steps - the steps of alg::Krylov against the CORALean oracle
//
// reach with alg::Krylov runs CORALean's LinearSys.reachKrylovSoundFloat, an enclosure at every
// sound dtype (reachKrylovSoundFloat_outer). Here against the oracle's linearSys.reachKrylovSound
// at nearest, bit for bit: every set at the end of a step and over it. The oracle takes CORA.cpp's
// tuning (the plan of every vector's windows, the Lyapunov weight it tried) and forms the windows,
// the brackets, the iterates and the sets itself. The shapes of the oracle's fixtures (a damped
// oscillator with a set of inputs, a constant input with an output row, a 6-state heat chain),
// a non-normal block whose weight is in use, a zero generator, states whose squares underflow,
// systems with unbalanced units (the oracle gets the scaled system that CORA.cpp ran), and random
// systems with inputs and outputs; the long tier adds a larger one and the 60-state chain.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_reach_krylov.m
// ORACLE: contDynamics/@linearSys/private/priv_initReach_Krylov.m
// ORACLE: contDynamics/@linearSys/private/priv_subspace_Krylov_jaweckiBound.m
// ORACLE: contDynamics/@linearSys/private/priv_exponential_Krylov_projected_linSysInput.m
// ORACLE: contDynamics/@linearSys/private/priv_krylov_R_uTrans.m
// ORACLE: contDynamics/@linearSys/private/priv_inputSolution_Krylov.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A problem: x' = A x + B u, y = C x (none: the state) from R0 with the input set U (none: no
/// input), N steps of dt, the tolerance and the order of the reduction.
struct Problem {
    Tensor A, B;
    std::optional<Tensor> C;
    Zonotope R0;
    std::optional<Zonotope> U;
    double dt = 0.0625;
    int steps = 8;
    double tol = 1e-10;
    int order = 20;
    std::size_t windows = 1; ///< the least number of windows of the center
    bool scaled = false;     ///< whether the run is expected in the states S^-1 x
};

/// The problem in the states S^-1 x with S = diag(2^e): S^-1 A S, S^-1 B, C S and S^-1 R0.
Problem aux_scaled(Problem P, const std::vector<int> &e) {
    const int64_t n = P.A.shape()[0];
    std::vector<double> s, inverse;
    for (const int k : e) {
        s.push_back(std::scalbn(1.0, k));
        inverse.push_back(std::scalbn(1.0, -k));
    }
    const Tensor row = Tensor::from_data(s, {1, n}), column = Tensor::from_data(inverse, {n, 1});
    P.A = P.A.multiply(column).multiply(row);
    P.B = P.B.multiply(column);
    P.C = (P.C ? *P.C : Tensor::eye(n)).multiply(row);
    P.R0 = Zonotope(P.R0.center().multiply(column.squeeze(-1)),
                    P.R0.generators().multiply(column.squeeze(-1)));
    return P;
}

/// reach with alg::Krylov against the oracle's linearSys.reachKrylovSound on the same plans.
void aux_compare(const std::string &what, const Problem &given) {
    // 1. CORA.cpp's run, its plans and weight traced
    const LinearSys sys(given.A, given.B, given.C);
    KrylovReachTrace trace;
    priv_trace_krylov(&trace);
    const alg::Krylov alg{.time_step = given.dt,
                          .zonotope_order = given.order,
                          .krylov_error = given.tol,
                          .krylov_step = 2};
    const auto R = sys.reach(
        {.initial_set = given.R0, .input_set = given.U, .t_final = given.steps * given.dt}, alg);
    priv_trace_krylov(nullptr);
    test::check(trace.scales.empty() != given.scaled, what + ": the states S^-1 x");
    // the system that ran
    const Problem P = trace.scales.empty() ? given : aux_scaled(given, trace.scales);
    test::check(!trace.plans.empty() && trace.plans[0].size() >= P.windows,
                what + ": the windows of the center");
    // 2. the oracle's run: B and the input set only with an input set
    std::optional<lean::VerifyWeight> cert;
    const int64_t n = P.A.shape()[0];
    if (trace.weighted && !trace.P.empty()) {
        cert = lean::VerifyWeight{Tensor::from_data(trace.P, {n, n}),
                                  Tensor::from_data(trace.L, {n, n}), trace.a, trace.growth};
    }
    const lean::LinearSys theirs(P.A, P.U ? std::optional<Tensor>(P.B) : std::nullopt, P.C);
    const Zonotope U = P.U ? *P.U : Zonotope(Tensor::zeros({0}), Tensor::zeros({0, 0}));
    const std::vector<lean::Step> steps = theirs.reach_krylov_sound(
        P.R0.center().expand_dims(-1), P.R0.generators().matrix_transpose(),
        U.center().expand_dims(-1), U.generators().matrix_transpose(), trace.plans, cert,
        machine_eps(), R.time_step, P.steps, P.order);
    // 3. every set at the end of a step and over it (C R0 before the first is not a step)
    test::check(steps.size() == R.time_interval.size() && steps.size() + 1 == R.time_point.size(),
                what + ": as many steps");
    for (std::size_t k = 0; k < steps.size() && k < R.time_interval.size(); ++k) {
        const std::string tag = what + ", step " + std::to_string(k + 1);
        test::check(
            oracle::agree(tag + ": the set at its end", R.time_point[k + 1], steps[k].time_point),
            tag + ": the set at its end");
        test::check(
            oracle::agree(tag + ": the set over it", R.time_interval[k], steps[k].time_interval),
            tag + ": the set over it");
    }
}

/// A box about c of radius r in every coordinate.
Zonotope aux_box(const std::vector<double> &c, double r) {
    const auto n = int64_t(c.size());
    return {Tensor::from_data(c, {n}), Tensor::eye(n) * r};
}

/// The heat chain of n states: -2 on the diagonal, 1 beside it.
Tensor aux_chain(int64_t n) {
    std::vector<double> a(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        a[std::size_t(i * n + i)] = -2.0;
        if (i > 0) {
            a[std::size_t(i * n + i - 1)] = 1.0;
        }
        if (i + 1 < n) {
            a[std::size_t(i * n + i + 1)] = 1.0;
        }
    }
    return Tensor::from_data(a, {n, n});
}

/// The heat chain of n states from 1 in its first tenth (at least the first state), its mean
/// temperature as the output.
Problem aux_heat_chain(int64_t n) {
    std::vector<double> x0(std::size_t(n), 0.0), c(std::size_t(n), 1.0 / double(n));
    for (std::size_t i = 0; i < std::max<std::size_t>(std::size_t(n) / 10, 1); ++i) {
        x0[i] = 1.0;
    }
    return {aux_chain(n),
            Tensor::zeros({n, 1}),
            Tensor::from_data(c, {1, n}),
            Zonotope(Tensor::from_data(x0, {n}), Tensor::zeros({0, n})),
            std::nullopt,
            0.0625,
            10,
            1e-12};
}

/// The fixtures' shapes: the oscillator, the constant input, the heat chain, a non-normal block.
void aux_fixtures() {
    // a damped oscillator from a box with a set of inputs (fixture 12409)
    aux_compare("oscillator", {Tensor({{-0.5, 1.0}, {-1.0, -0.5}}), Tensor({{0.0}, {1.0}}),
                               std::nullopt, aux_box({1.0, 0.0}, 0.0625),
                               Zonotope(Tensor::from_data({0.0}, {1}), Tensor({{0.25}}))});
    // a constant input and an output row, no generator (fixture 12410)
    aux_compare("constant input",
                {Tensor({{-1.0, 0.5, 0.0}, {0.0, -2.0, 1.0}, {0.25, 0.0, -1.5}}),
                 Tensor({{1.0}, {0.0}, {0.5}}), Tensor({{1.0, 1.0, 0.0}}),
                 Zonotope(Tensor::from_data({1.0, -1.0, 0.5}, {3}), Tensor::zeros({0, 3})),
                 Zonotope(Tensor::from_data({1.0}, {1}), Tensor::zeros({0, 1})), 0.125, 10});
    // start vectors whose squares underflow, and one of zeros
    aux_compare("tiny start",
                {Tensor({{-0.5, 1.0}, {-1.0, -0.5}}), Tensor({{0.0}, {1.0}}), std::nullopt,
                 Zonotope(Tensor({0x1p-700, 0x1p-701}), Tensor({{0x1p-703, 0.0}, {0.0, 0.0}})),
                 std::nullopt});
    // a heat chain of six states (fixture 12411 has sixty: the long tier), no input
    aux_compare("heat chain", aux_heat_chain(6));
    // a stable non-normal block: the carried error grows, the Lyapunov weight is tried
    aux_compare("non-normal",
                {Tensor({{-1.0, 8.0, 0.0}, {0.0, -1.0, 8.0}, {0.0, 0.0, -1.0}}),
                 Tensor({{0.0}, {0.0}, {1.0}}), Tensor({{1.0, 0.0, 0.0}}),
                 aux_box({0.1, 0.0, 0.1}, 0.01),
                 Zonotope(Tensor::from_data({0.2}, {1}), Tensor({{0.1}})), 0.04, 50, 1e-10, 5});
    // the last state of an integrator chain: values so small that the iterates' errors show
    std::vector<double> chain(100, 0.0), first(10, 0.0), last(10, 0.0);
    for (std::size_t i = 1; i < 10; ++i) {
        chain[i * 10 + i - 1] = 1.0;
    }
    first[0] = 1.0, last[9] = 1.0;
    aux_compare(
        "integrator chain",
        {Tensor::from_data(chain, {10, 10}), Tensor::from_data(first, {10, 1}),
         Tensor::from_data(last, {1, 10}), Zonotope(Tensor::zeros({10}), Tensor::zeros({0, 10})),
         Zonotope(Tensor::from_data({1.0}, {1}), Tensor::eye(1)), 0x1p-4, 4, 1e-100, 20, 0});
    // a zero generator of R0 stays a zero step
    aux_compare("zero generator",
                {Tensor({{-1.0, 2.0}, {-2.0, -1.0}}), Tensor::zeros({2, 1}), std::nullopt,
                 Zonotope(Tensor::from_data({1.0, 0.5}, {2}), Tensor({{0.1, 0.0}, {0.0, 0.0}})),
                 std::nullopt, 0.05, 6});
}

/// States whose halves are subnormal and whose squares underflow in the norm of a window's start:
/// one fast state, a fast one beside a slow one, a rotation with an input (fixtures 14005 to
/// 14007).
void aux_tiny_states() {
    const double tiny = std::ldexp(1.0, -1016), box = std::ldexp(1.0, -1019);
    aux_compare("tiny, one state", {Tensor({{-10.0}}), Tensor::zeros({1, 1}), std::nullopt,
                                    aux_box({tiny}, box), std::nullopt, 0.25});
    aux_compare("tiny, a slow state",
                {Tensor({{-1.0, 0.0}, {0.0, -100.0}}), Tensor::zeros({2, 1}), std::nullopt,
                 Zonotope(Tensor({1.0, tiny}), Tensor({{0.125, 0.0}, {0.0, box}})), std::nullopt,
                 0.0625, 4});
    aux_compare("tiny, an input",
                {Tensor({{-20.0, 8.0}, {-8.0, -20.0}}), Tensor({{0.0}, {tiny}}), std::nullopt,
                 Zonotope(Tensor({tiny, -tiny}), Tensor({{box, 0.0}, {0.0, 2.0 * box}})),
                 Zonotope(Tensor({1.0}), Tensor({{0.5}})), 0.125, 6});
    // decays through the smallest numbers to 0
    aux_compare("tiny, to zero", {Tensor({{-10.0}}), Tensor::zeros({1, 1}), std::nullopt,
                                  aux_box({1e-300}, 1e-301), std::nullopt, 1.0, 8});
}

/// Matrices whose e^{tA} does not decay, over horizons where the weight with a growth is tried: a
/// double integrator with a set of inputs, an oscillator, an unstable state (as the fixtures 14035
/// and 14036).
void aux_growing_systems() {
    aux_compare("growth, integrator",
                {Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor({{0.0}, {1.0}}), std::nullopt,
                 aux_box({1.0, 1.0}, 0.125), Zonotope(Tensor({0.0}), Tensor({{0.25}})), 0.25, 16});
    aux_compare("growth, oscillator",
                {Tensor({{0.0, 1.0}, {-9.0, 0.0}}), Tensor::zeros({2, 1}), std::nullopt,
                 aux_box({1.0, 0.0}, 0.125), std::nullopt, 0.0625, 16});
    aux_compare("growth, unstable",
                {Tensor({{0.25, 4.0}, {0.0, -2.0}}), Tensor::zeros({2, 1}), std::nullopt,
                 aux_box({1.0, 1.0}, 0.125), std::nullopt, 0.125, 16});
}

/// Long horizons from (0, 1), whose one window is cut before the error of its iterates grows: the
/// plans that alg::Krylov chose are sent. From (0, 1) the bound of a window is not made of rounding
/// errors, which another backend amplifies to other values.
void aux_cut_windows() {
    Problem P{Tensor({{-1.0, 8.0}, {0.0, -1.0}}),
              Tensor::zeros({2, 1}),
              std::nullopt,
              aux_box({0.0, 1.0}, 0.125),
              std::nullopt,
              0.25,
              60};
    P.windows = 2;
    aux_compare("cut, non-normal", P);
    P.A = Tensor({{0.0, 1.0}, {0.0, 0.0}});
    P.B = Tensor({{0.0}, {1.0}});
    P.U = Zonotope(Tensor({0.0}), Tensor({{0.25}}));
    P.dt = 1.0;
    aux_compare("cut, integrator with an input", P);
}

/// Oscillators x'' = -w^2 x, which run in the states S^-1 x: the state as the output, then an input
/// and output rows; and a random system of four states with units from 2^-9 to 2^6.
void aux_unbalanced_units(oracle::Random &rnd) {
    Problem P{Tensor({{0.0, 1.0}, {-100.0, 0.0}}),
              Tensor({{0.0}, {1.0}}),
              std::nullopt,
              aux_box({1.0, 0.0}, 0.125),
              std::nullopt,
              0.0625,
              8};
    P.scaled = true;
    aux_compare("units, oscillator", P);
    // a damped one with an input and three output rows, one of them zero
    P.A = Tensor({{0.0, 1.0}, {-1e4, -2.0}});
    P.C = Tensor({{1.0, 0.0}, {0.5, 0.25}, {0.0, 0.0}});
    P.U = Zonotope(Tensor({1.0}), Tensor({{0.25}}));
    P.dt = 0.0078125;
    P.steps = 12;
    aux_compare("units, damped with an input", P);
    // four random states, moved to other units
    P = {rnd.matrix(4, 4) - Tensor::eye(4) * 3.0,
         rnd.matrix(4, 1),
         rnd.matrix(2, 4),
         Zonotope(rnd.matrix(4, 1).squeeze(-1), rnd.matrix(2, 4) * 0.1),
         Zonotope(Tensor({0.5}), Tensor({{0.25}})),
         0.03125,
         8};
    P = aux_scaled(P, {-9, 0, 6, -3});
    P.scaled = true;
    aux_compare("units, random", P);
}

/// Random stable systems of first to last states with inputs and outputs (the oracle's time
/// grows fast with the order: about 21, 55 and 125 s for the orders 4, 5 and 6).
void aux_random(oracle::Random &rnd, int64_t first, int64_t last) {
    for (int64_t n = first; n <= last; ++n) {
        const Tensor A = rnd.matrix(n, n) - Tensor::eye(n) * 3.0;
        const Zonotope R0(rnd.matrix(n, 1).squeeze(-1), rnd.matrix(2, n) * 0.1);
        const Zonotope U(rnd.matrix(2, 1).squeeze(-1) * 0.1, rnd.matrix(2, 2) * 0.05);
        aux_compare("random " + std::to_string(n),
                    {A, rnd.matrix(n, 2), rnd.matrix(2, n), R0, U, 0.03125, 12, 1e-10, 3});
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("linearSys.reachKrylovSound", [](oracle::Random &rnd) {
        // the fixtures' shapes and random systems
        aux_fixtures();
        aux_tiny_states();
        aux_growing_systems();
        aux_cut_windows();
        aux_unbalanced_units(rnd);
        aux_random(rnd, 3, 4);
        // the long tier: a larger random system, and once the 60-state chain (6 oracle minutes)
        if (test::long_tier()) {
            aux_random(rnd, 5, 5);
            if (oracle::pass() == "lean") {
                aux_compare("heat chain 60", aux_heat_chain(60));
            }
        }
    });
    return test::finish("alg::Krylov's steps against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

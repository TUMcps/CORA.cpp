// test_lean_linear_sys_verify_support - verify's sound support function algorithm against CORALean
//
// A system whose balanced logarithmic norm or energy weight bounds the growth of e^{tA} runs
// CORALean's LinearSys.verifySupportFuncFloat: the exponential as a matrix and a balanced radius,
// the directions with their error carried by the growth bound, CORA's distances from above and
// below with the input's terms, and the exact unverified times. Here against the oracle, bit for
// bit at nearest: e^{A dt} and its radius on random stable systems and a stiff one; the verdict,
// the passes, the last step size and count and the falsifying time of verify on heat-like chains
// (one to four passes, falsified, unsafe rows, an output matrix); the energy weight of beams;
// verify on a beam, on systems that grow (mu T > 1), and with inputs; systems with states that no
// halfspace sees, also none at all (LinearSys.verifySupportReducedFloat). HEAT01 and the ARCH beams
// are left out: the oracle takes over half an hour for HEAT01's 125 states. Every pass is compared
// value by value with the oracle's trace (errors, curvature, inputs, distances, flags).

// Authors:       Claude Opus 5.5
// Written:       17-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/verify.m
// ORACLE: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m
// ORACLE: coracpp/linearSys/verify_energy
// ORACLE: coracpp/linearSys/verify_exp_ball

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_output_states.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_energy.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"
#include "dynamics/linear_sys/private/priv_verify_growth.h"
#include "oracle_testing.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kFuel = 1000; // passes the oracle may run

/// e^{A dt} and its radius, CORA.cpp's against the oracle's.
void aux_ball(const std::string &name, const Tensor &A, double dt) {
    const int64_t n = A.shape()[0];
    const std::vector<double> s = priv_verify_balance_scales(A.data(), n);
    const std::optional<VerifyExpBall> mine = priv_verify_exp_ball(A, s, dt);
    const std::optional<lean::VerifyExpBall> theirs = lean::LinearSys(A).exp_ball(dt);
    test::check(mine.has_value() == theirs.has_value(), name + ": both or neither");
    if (!mine || !theirs) {
        return;
    }
    test::oracle::check(name + " D", mine->D, theirs->D);
    test::oracle::check(name + " r", mine->r, theirs->r);
}

/// A row of the halfspaces C_s y <= d as verify builds it: a safe a'y <= b as it is, an unsafe one
/// as -a'y <= -b.
struct Row {
    std::vector<double> a;
    double b;
    bool safe;
    /// The times at which the row is required, the whole horizon without them.
    std::optional<std::array<double, 2>> window = std::nullopt;
};

/// The candidate that verify tries, a weight of the states that the rows see, on all states: the
/// oracle cuts it to these states again.
std::vector<lean::VerifyGrowthCandidate> aux_weight(const std::string &name, const LinearSys &sys,
                                                    const std::vector<double> &Cs, double t_final) {
    const std::vector<int64_t> states = priv_output_states(sys, Cs);
    const auto k = static_cast<int64_t>(states.size()), n = sys.dim();
    const std::vector<double> A = priv_select_states(sys, states).A().data();
    const std::vector<double> s = priv_verify_balance_scales(A, k);
    const std::optional<VerifyGrowth> g = priv_verify_growth(A, s, k, t_final);
    test::check(g.has_value(), name + ": a weight is accepted");
    if (!g) {
        return {};
    }
    std::vector<double> P(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < k; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            P[std::size_t(states[std::size_t(i)] * n + states[std::size_t(j)])] =
                g->P[std::size_t(i * k + j)];
        }
    }
    return {{g->rate, Tensor::from_data(P, {n, n})}};
}

/// The values of a matrix of the oracle's trace against the first rows of CORA.cpp's.
void aux_same_values(const std::string &name, const std::vector<double> &mine,
                     const Tensor &theirs) {
    const std::vector<double> t = theirs.data();
    test::check(t.size() == mine.size() && !t.empty(), name + ": " + std::to_string(mine.size()) +
                                                           " values, the oracle's " +
                                                           std::to_string(t.size()));
    const auto size = static_cast<int64_t>(std::min(t.size(), mine.size()));
    test::oracle::check(name, Tensor::from_data({mine.begin(), mine.begin() + size}, {size}),
                        Tensor::from_data({t.begin(), t.begin() + size}, {size}));
}

/// Every pass of verify, CORA.cpp's record against the oracle's trace, value by value.
void aux_same_passes(const std::string &name, const std::vector<VerifySupportPassRecord> &mine,
                     const std::vector<lean::VerifySupportPass> &theirs) {
    test::check(mine.size() == theirs.size(), name + ": the same passes");
    for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
        const std::string at = name + " pass " + std::to_string(i);
        const VerifySupportPassRecord &a = mine[i];
        const lean::VerifySupportPass &b = theirs[i];
        test::oracle::check(at + " step size", a.time_step, b.time_step);
        test::oracle::check(at + " steps", int64_t(a.steps), b.num_steps);
        test::check(a.outcome == b.outcome, at + ": " + a.outcome + " as " + b.outcome);
        test::check(a.ran == b.ran, at + ": run by both or neither");
        if (!a.ran || !b.ran) {
            continue;
        }
        test::oracle::check(at + " rD", a.r_d, b.r_d);
        test::oracle::check(at + " Y", a.Y, b.Y);
        test::oracle::check(at + " f", a.f, b.f);
        test::oracle::check(at + " betaF", a.beta_f, b.beta_f);
        test::oracle::check(at + " betaW", a.beta_w, b.beta_w);
        test::oracle::check(at + " betaG", a.beta_g, b.beta_g);
        test::oracle::check(at + " betaU", a.beta_u, b.beta_u);
        // the values of every step
        aux_same_values(at + " E", a.E, b.E);
        aux_same_values(at + " up", a.up, b.up);
        aux_same_values(at + " curv", a.curv, b.curv);
        aux_same_values(at + " inputG", a.input_g, b.input_g);
        aux_same_values(at + " cw", a.cw, b.cw);
        aux_same_values(at + " cwd", a.cwd, b.cwd);
        aux_same_values(at + " cov", a.cov, b.cov);
        aux_same_values(at + " cin", a.cin, b.cin);
        aux_same_values(at + " low", a.low, b.low);
        std::vector<bool> flags;
        for (const std::vector<bool> &row : b.flag) {
            flags.insert(flags.end(), row.begin(), row.end());
        }
        test::check(flags == a.flag, at + ": the flags");
    }
}

/// The growth bound of the reply in the factors of the last pass, and its witness: CORA.cpp's
/// initial state up to the rounding of c + G b.
void aux_same_values_of_verdict(const std::string &name, const VerifyResult &mine,
                                const std::vector<VerifySupportPassRecord> &passes,
                                const Zonotope &R0, const lean::VerifySupportRun &theirs) {
    if (!passes.empty() && passes.back().ran) {
        const VerifySupportPassRecord &last = passes.back();
        const double f = theirs.mu <= 0 ? 1.0 : std::exp(theirs.mu * last.time_step);
        test::oracle::check(name + " Y of kappa", last.Y, std::max(1.0, theirs.kappa));
        test::check(last.f == f, name + ": f of mu");
    }
    test::check(mine.falsification.has_value() == theirs.witness.has_value(),
                name + ": a witness with a violation");
    if (mine.falsification && theirs.witness) {
        // proven witnesses only; CORA.cpp keeps the center for a generator the row does not see
        const std::vector<double> x0 = mine.falsification->x0.data(), c = R0.center().data();
        for (std::size_t i = 0; i < x0.size() && i < theirs.witness->x0.size(); ++i) {
            const bool same =
                std::abs(x0[i] - theirs.witness->x0[i]) <= 1e-12 * (1 + std::abs(x0[i]));
            test::check(!theirs.witness->proven || same || x0[i] == c[i],
                        name + ": the initial state of the witness");
        }
        test::check(x0.size() == theirs.witness->x0.size(), name + ": the size of the state");
    }
}

/// verify of x' = A x + B u, u in U (y = C x) from R0 against the rows, CORA.cpp's against the
/// oracle's; no input without B. Weighted, the oracle gets the candidate of priv_verify_growth;
/// with a grid both take its steps, else each its own defaults.
void aux_verify(const std::string &name, const Tensor &A, const std::optional<Tensor> &C,
                const Zonotope &R0, const std::vector<Row> &rows, double t_final,
                const std::optional<Tensor> &B = std::nullopt,
                const std::optional<Zonotope> &U = std::nullopt, bool weighted = false,
                const std::optional<lean::VerifyStepGrid> &grid = std::nullopt) {
    const int64_t n = A.shape()[0];
    const int64_t p = C ? C->shape()[0] : n;
    // the rows as specifications, and as C_s y <= d_s
    std::vector<Specification> specs;
    std::vector<double> Cs, d;
    std::vector<std::optional<std::array<double, 2>>> windows;
    for (const Row &r : rows) {
        const Polytope H = test::halfspace(test::column(r.a), r.b);
        specs.push_back(r.safe ? Specification::safe_set(H) : Specification::unsafe_set(H));
        if (r.window) {
            specs.back() = specs.back().with_time((*r.window)[0], (*r.window)[1]);
        }
        windows.push_back(r.window);
        for (double v : r.a) {
            Cs.push_back(r.safe ? v : -v);
        }
        d.push_back(r.safe ? r.b : -r.b);
    }
    // CORA.cpp's verify, and the oracle's run on the same rows
    const auto S = static_cast<int64_t>(rows.size());
    const LinearSys sys(A, B ? *B : A.zeros_like({n, 1}), C);
    const Zonotope none(A.zeros_like({1}), A.zeros_like({0, 1}));
    alg::ReachAvoidSupportFunction options;
    if (grid) {
        options.steps = static_cast<int>(grid->steps);
        options.shrink = grid->shrink;
    }
    std::vector<VerifySupportPassRecord> passes;
    priv_trace_verify_support(&passes);
    const VerifyResult mine = sys.verify({R0, B ? *U : none, t_final}, specs, options);
    priv_trace_verify_support(nullptr);
    // the oracle gets the weight where verify took it, and lists the passes of that run alone
    const bool took_weight =
        std::any_of(passes.begin(), passes.end(), [](const auto &pass) { return pass.weighted; });
    std::vector<VerifySupportPassRecord> plain;
    if (took_weight) {
        // the passes before the run with a weight are those of the oracle's run without one
        std::copy_if(passes.begin(), passes.end(), std::back_inserter(plain),
                     [](const auto &pass) { return !pass.weighted; });
        std::erase_if(passes, [](const auto &pass) { return !pass.weighted; });
    }
    std::vector<lean::VerifyGrowthCandidate> growth;
    if (weighted && took_weight) {
        growth = aux_weight(name, sys, Cs, t_final);
    }
    // on the boundary verify makes no pass; CORALean would refine to the smallest step
    const bool boundary = passes.empty() && plain.empty() && !mine.verified && !mine.falsification;
    const lean::VerifySupportRun theirs = lean::LinearSys(A, B, C).verify_support_func(
        R0.center().expand_dims(-1), R0.generators().matrix_transpose(),
        Tensor::from_data(Cs, {S, p}), Tensor::from_data(d, {S, 1}), t_final,
        numerics::kMinTimeStep, boundary ? 1 : kFuel, U, growth, grid, true, windows, true);
    if (boundary) {
        test::check(!theirs.verified && !theirs.falsified,
                    name + ": CORALean decides nothing either");
        return;
    }
    aux_same_passes(name, passes, theirs.trace);
    aux_same_values_of_verdict(name, mine, passes, R0, theirs);
    if (!plain.empty()) {
        const lean::VerifySupportRun before = lean::LinearSys(A, B, C).verify_support_func(
            R0.center().expand_dims(-1), R0.generators().matrix_transpose(),
            Tensor::from_data(Cs, {S, p}), Tensor::from_data(d, {S, 1}), t_final,
            numerics::kMinTimeStep, static_cast<int64_t>(plain.size()), U, {}, grid, true, windows);
        aux_same_passes(name + " unweighted", plain, before.trace);
    }
    // the verdict and the passes
    test::oracle::check(name + " verified", mine.verified, theirs.verified);
    test::oracle::check(name + " falsified", mine.falsification.has_value(), theirs.falsified);
    test::oracle::check(name + " iterations", int64_t(mine.iterations), theirs.iterations);
    test::oracle::check(name + " steps", int64_t(mine.num_steps), theirs.num_steps);
    test::oracle::check(name + " step size", mine.time_step, theirs.time_step);
    if (mine.falsification && theirs.fals_step) {
        test::oracle::check(name + " falsifying time", mine.falsification->time,
                            double(*theirs.fals_step) * theirs.time_step);
    }
}

/// y = x_1 + .. + x_4 of a constant state against y <= 0, where a partial sum overflows: the oracle
/// at nearest takes -Inf for verified and Inf for falsified, CORA.cpp gives no verdict (a
/// departure).
void aux_overflow(const std::string &name, const std::vector<double> &x0, bool lean_verified) {
    const Tensor A = Tensor::zeros({4, 4}), C({{1.0, 1.0, 1.0, 1.0}});
    const lean::VerifySupportRun theirs =
        lean::LinearSys(A, std::nullopt, C)
            .verify_support_func(Tensor::from_data(x0, {4, 1}), Tensor::zeros({4, 0}),
                                 Tensor({{1.0}}), Tensor({{0.0}}), 1.0, numerics::kMinTimeStep, 1,
                                 std::nullopt);
    test::check(theirs.verified == lean_verified && theirs.falsified == !lean_verified,
                name + ": the oracle's verdict at nearest");
    const VerifyResult mine =
        LinearSys(A, Tensor::zeros({4, 1}), C)
            .verify({Zonotope(Tensor::from_data(x0, {4}), Tensor::zeros({0, 4})),
                     Zonotope(Tensor::zeros({1}), Tensor::zeros({0, 1})), 1.0},
                    {Specification::safe_set(test::halfspace(test::column({1.0}), 0.0))},
                    alg::ReachAvoidSupportFunction{});
    test::check(!mine.verified && !mine.falsification, name + ": no verdict here");
}

/// The heat equation on a chain of n cells: -2 on the diagonal, 1 beside it, the ends insulated.
Tensor aux_chain(int64_t n, double k) {
    std::vector<double> a(std::size_t(n) * n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        const double left = i > 0 ? k : 0, right = i + 1 < n ? k : 0;
        a[std::size_t(i) * n + i] = -(left + right) - (i == 0 ? k : 0);
        if (i > 0) {
            a[std::size_t(i) * n + i - 1] = k;
        }
        if (i + 1 < n) {
            a[std::size_t(i) * n + i + 1] = k;
        }
    }
    return Tensor::from_data(a, {n, n});
}

/// A beam of h masses m_i on springs k (fixed ends), damping alpha + beta K, and z inputs pushing
/// the last mass: [[0, I, 0], [-K, -C, F], [0, 0, 0]] with K = M^-1 K_s.
Tensor aux_beam(int64_t h, double k, const std::vector<double> &m, double alpha, double beta,
                int64_t z) {
    const int64_t n = 2 * h + z;
    std::vector<double> a(std::size_t(n) * n, 0.0);
    auto at = [&](int64_t i, int64_t j) -> double & { return a[std::size_t(i * n + j)]; };
    for (int64_t i = 0; i < h; ++i) {
        at(i, h + i) = 1.0;
        const double mi = m[std::size_t(i) % m.size()];
        for (int64_t j = std::max<int64_t>(0, i - 1); j <= std::min(h - 1, i + 1); ++j) {
            const double kij = (i == j ? 2.0 * k : -k) / mi;
            at(h + i, j) = -kij;
            at(h + i, h + j) = -(i == j ? alpha + beta * kij : beta * kij);
        }
    }
    for (int64_t q = 0; q < z; ++q) {
        at(2 * h - 1 - q, 2 * h + q) = 1.0 / double(q + 1);
    }
    return Tensor::from_data(a, {n, n});
}

/// The energy weight and its growth factor, CORA.cpp's against the oracle's.
void aux_energy(const std::string &name, const Tensor &A, double t_final) {
    const int64_t n = A.shape()[0];
    const std::vector<double> a = A.data();
    const std::optional<EnergyWeight> w = priv_verify_energy_weight(a, n, 1.0 / t_final);
    const lean::VerifyEnergyGrowth theirs = lean::LinearSys(A).energy_growth(t_final);
    test::check(w.has_value() == theirs.P.has_value(), name + ": a weight on both or neither");
    if (w && theirs.P) {
        std::vector<double> P(std::size_t(n) * n, 0.0);
        for (int64_t i = 0; i < n; ++i) {
            for (const auto &[j, v] : w->P[std::size_t(i)]) {
                P[std::size_t(i * n + j)] = v;
            }
        }
        test::oracle::check(name + " P", Tensor::from_data(P, {n, n}), *theirs.P);
    }
    const std::vector<double> s = priv_verify_balance_scales(a, n);
    const std::optional<double> kappa = priv_verify_energy_growth(a, s, n, 1.0 / t_final);
    test::check(kappa.has_value() == theirs.kappa.has_value(),
                name + ": accepted by both or neither");
    if (kappa && theirs.kappa) {
        test::oracle::check(name + " kappa", *kappa, *theirs.kappa);
    }
}

/// Three positions and velocities x'' = -K x - x' whose stiffness K_23 is off by delta, so no
/// masses make M K symmetric and the positions couple with the velocities in the flow matrix.
Tensor aux_skewed(double delta) {
    const std::vector<double> K{4, -1, -1, -1, 4, -1 - delta, -1, -1, 4};
    std::vector<double> a(36, 0.0);
    for (std::size_t i = 0; i < 3; ++i) {
        a[i * 6 + 3 + i] = 1.0;
        a[(3 + i) * 6 + 3 + i] = -1.0;
        for (std::size_t j = 0; j < 3; ++j) {
            a[(3 + i) * 6 + j] = -K[i * 3 + j];
        }
    }
    return Tensor::from_data(a, {6, 6});
}

/// A box about c of radius r in every coordinate.
Zonotope aux_box(const std::vector<double> &c, double r) {
    const auto n = static_cast<int64_t>(c.size());
    std::vector<double> G(std::size_t(n) * n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        G[std::size_t(i) * n + i] = r;
    }
    return {Tensor::from_data(c, {n}), Tensor::from_data(G, {n, n})};
}

/// The states that no halfspace sees, over all sizes: growths, chains, rows apart, a weight,
/// nothing visible and random systems.
void all_visible_sizes() {
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // a growing state beside a decaying one that no output sees, before and after it
        const Zonotope X0(Tensor({1.0, 0.0}), Tensor::zeros({0, 2}));
        for (const double g : {50.0, 58.0, 300.0, 800.0}) {
            const std::string at = "beside growth " + std::to_string(int(g));
            const Tensor A({{-1.0, 0.0}, {0.0, g}}), swapped({{g, 0.0}, {0.0, -1.0}});
            const Zonotope Y0(Tensor({0.0, 1.0}), Tensor::zeros({0, 2}));
            aux_verify(at + " holds", A, std::nullopt, X0, {{{1, 0}, 1.01, true}}, 1.0);
            aux_verify(at + " violated later", A, std::nullopt, X0, {{{-1, 0}, -0.5, true}}, 1.0);
            aux_verify(at + " swapped", swapped, std::nullopt, Y0, {{{0, 1}, 1.01, true}}, 1.0);
            // read by the output, but not by the halfspace
            aux_verify(at + " through C", A, Tensor({{0.5, 0.0}, {1.0, 1.0}}), X0,
                       {{{1, 0}, 0.51, true}}, 1.0);
        }
        // a chain x_4 -> x_3 -> x_2 -> x_1 beside two growing states that it does not read
        Tensor chain({{-1.0, 1.0, 0.0, 0.0, 0.0, 0.0},
                      {0.0, -1.0, 1.0, 0.0, 0.0, 0.0},
                      {0.0, 0.0, -1.0, 1.0, 0.0, 0.0},
                      {0.0, 0.0, 0.0, -1.0, 0.0, 0.0},
                      {1.0, 0.0, 0.0, 0.0, 90.0, 0.0},
                      {0.0, 0.0, 0.0, 0.0, 1.0, 60.0}});
        const Zonotope R0 = aux_box({0.0, 0.0, 0.0, 1.0, 0.0, 0.0}, 0.0625);
        const Zonotope U(Tensor({0.1, -0.1}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
        const Tensor B({{0.0, 0.0}, {0.5, 0.0}, {0.0, 0.25}, {0.125, 0.0}, {1.0, 1.0}, {0.0, 1.0}});
        for (int64_t i = 0; i < 4; ++i) {
            std::vector<double> row(6, 0.0);
            row[std::size_t(i)] = 1.0;
            const std::string at = "chain from " + std::to_string(i);
            for (const double d : {1.5, 0.4, 0.05}) {
                const std::string to = at + " to " + std::to_string(d);
                aux_verify(to, chain, std::nullopt, R0, {{row, d, true}}, 2.0);
                aux_verify(to + " input", chain, std::nullopt, R0, {{row, d, true}}, 2.0, B, U);
            }
        }
        // two rows that see the states 0 and 3 of a diagonal system
        const Tensor apart = Tensor({{-1.0, 0.0, 0.0, 0.0},
                                     {0.0, 400.0, 0.0, 0.0},
                                     {0.0, 0.0, 2.0, 0.0},
                                     {0.0, 0.0, 0.0, -0.5}});
        aux_verify("apart", apart, std::nullopt, aux_box({1.0, 0.0, 0.0, 1.0}, 0.0625),
                   {{{1, 0, 0, 0}, 1.1, true}, {{0, 0, 0, 1}, 1.1, true}}, 3.0);
        // the visible part needs a weight: an integrator beside a growing state
        const Tensor beside({{0.0, 0.0, 1.0}, {0.0, 30.0, 0.0}, {0.0, 0.0, 0.0}});
        for (const double d : {112.0, 100.0}) {
            aux_verify("integrator beside growth", beside, std::nullopt,
                       aux_box({1.0, 1.0, 1.0}, 0.0625), {{{1, 0, 0}, d, true}}, 100.0,
                       std::nullopt, std::nullopt, true);
        }
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // no visible state: y = 0 against y <= d
        const Tensor A({{-1.0, 0.0}, {0.0, 58.0}}), C({{0.0, 0.0}});
        const Zonotope R0 = aux_box({1.0, 1.0}, 0.0625), U(Tensor({0.1}), Tensor({{0.05}}));
        for (const double d : {1.0, 0.25, -1.0}) {
            const std::string at = "nothing visible, " + std::to_string(d);
            aux_verify(at, A, C, R0, {{{1}, d, true}}, 1.0);
            aux_verify(at + ", input", A, C, R0, {{{1}, d, true}}, 1.0, Tensor({{1.0}, {1.0}}), U);
        }
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &rnd) {
        // random systems with blocks that the row does not see
        for (int k = 0; k < 40; ++k) {
            const int64_t n = 2 + k % 5, seen = 1 + k % 3 % n;
            std::vector<double> a = (rnd.matrix(n, n) - Tensor::eye(n)).data();
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    // the states from `seen` on read all, the first ones only one another
                    a[std::size_t(i * n + j)] *= i < seen && j >= seen ? 0.0 : 1.0;
                }
            }
            std::vector<double> row(std::size_t(n), 0.0), c(std::size_t(n), 0.0);
            row[0] = c[0] = 1.0;
            const Zonotope R0 = aux_box(c, 0.0625);
            for (const double d : {40.0, 1.1, 0.9}) {
                aux_verify("random " + std::to_string(k) + " to " + std::to_string(d),
                           Tensor::from_data(a, {n, n}), std::nullopt, R0, {{row, d, true}}, 1.0);
            }
        }
    });
}


// Knife edges -------------------------------------------------------------------------------------

/// x' = A x + B u against one halfspace a'x <= d, in one pass of 8 steps.
struct Edge {
    Tensor A, B;
    Zonotope R0, U;
    std::vector<double> a;
    double t_final;
    std::optional<std::array<double, 2>> window = std::nullopt;
};

/// verify of the edge case with the offset d, one pass.
VerifyResult aux_one_pass(const Edge &E, double d) {
    alg::ReachAvoidSupportFunction options;
    options.steps = 8;
    options.shrink = std::ldexp(1.0, -45);
    Specification spec = Specification::safe_set(test::halfspace(test::column(E.a), d));
    if (E.window) {
        spec = spec.with_time((*E.window)[0], (*E.window)[1]);
    }
    return LinearSys(E.A, E.B).verify({E.R0, E.U, E.t_final}, {spec}, options);
}

/// The offsets on either side of the edge where verify stops to verify, and of the one where it
/// starts to falsify: whatever term of the distances is off by one unit in the last place, a flag
/// or a falsification differs from the oracle's.
void aux_edge_cases(const std::string &name, const Edge &E) {
    for (const bool falsify : {false, true}) {
        const auto holds = [&](double d) {
            const VerifyResult r = aux_one_pass(E, d);
            return falsify ? r.falsification.has_value() : !r.verified;
        };
        double yes = -1e3, no = 1e3;
        const bool sides = holds(yes) && !holds(no);
        test::check(sides, name + ": both sides of the edge");
        for (int i = 0; sides && i < 100; ++i) {
            const double mid = yes + 0.5 * (no - yes);
            if (mid == yes || mid == no) {
                break;
            }
            (holds(mid) ? yes : no) = mid;
        }
        for (const double d : {yes, no}) {
            if (sides) {
                aux_verify(name + (falsify ? " falsify" : " verify"), E.A, std::nullopt, E.R0,
                           {{E.a, d, true, E.window}}, E.t_final, E.B, E.U, false,
                           lean::VerifyStepGrid{8, std::ldexp(1.0, -45)});
            }
        }
    }
}

/// The edges with the state, a constant input, a varying one and all of them moving the row.
void knife_edges() {
    const Tensor turn({{-0.25, 2.0}, {-2.0, -0.25}}), B({{1.0, 0.0}, {0.5, 1.0}});
    const Zonotope rest(Tensor({0.0, 0.0}), Tensor::zeros({0, 2}));
    const Zonotope moving = aux_box({1.0, 0.25}, 0.125);
    const Zonotope none(Tensor({0.0, 0.0}), Tensor::zeros({0, 2}));
    const Zonotope steady(Tensor({0.7, -0.3}), Tensor::zeros({0, 2}));
    const Zonotope varying(Tensor({0.0, 0.0}), Tensor({{0.5, 0.125}, {0.0, 0.25}}));
    const Zonotope both(Tensor({0.7, -0.3}), Tensor({{0.5, 0.125}, {0.0, 0.25}}));
    test::oracle::run("linearSys.verifySupportFunc", [&](test::oracle::Random &) {
        aux_edge_cases("state", {turn, B, moving, none, {0.6, 0.8}, 1.5});
        aux_edge_cases("constant input", {turn, B, rest, steady, {0.6, 0.8}, 1.5});
        aux_edge_cases("varying input", {turn, B, rest, varying, {-1.0, 0.5}, 1.5});
        aux_edge_cases("all", {turn, B, moving, both, {0.6, -0.8}, 1.5});
    });
}


// Time windows ------------------------------------------------------------------------------------

/// Halfspaces required in windows of their own: ends inside steps and on them, a violation before,
/// in and after the window, with inputs, two rows, and a run with a weight.
void time_windows() {
    const Tensor turn({{-0.25, 2.0}, {-2.0, -0.25}}), B({{1.0, 0.0}, {0.5, 1.0}});
    const Zonotope moving = aux_box({1.0, 0.25}, 0.125);
    const Zonotope both(Tensor({0.2, -0.1}), Tensor({{0.25, 0.0625}, {0.0, 0.125}}));
    test::oracle::run("linearSys.verifySupportFunc", [&](test::oracle::Random &) {
        // ends on steps of 1/8, between them, at the start and at the horizon
        for (const auto &[from, to] :
             {std::pair{0.0, 0.75}, std::pair{0.25, 0.375}, std::pair{0.3, 0.7},
              std::pair{0.8125, 1.5}, std::pair{1.1, 1.4}}) {
            const std::array<double, 2> window{from, to};
            for (const double d : {0.2, 0.7, 1.3}) {
                aux_verify("window " + std::to_string(from) + " " + std::to_string(d), turn,
                           std::nullopt, moving, {{{0.6, 0.8}, d, true, window}}, 1.5, B, both);
            }
        }
        aux_verify("two windows", turn, std::nullopt, moving,
                   {{{1, 0}, 2.0, true, std::array<double, 2>{0.1, 0.4}},
                    {{0, 1}, 0.1, true, std::array<double, 2>{0.9, 1.25}}},
                   1.5, B, both);
        // a violation at the start that no window contains
        aux_verify("after the start", turn, std::nullopt, moving,
                   {{{1, 0}, 0.5, true, std::array<double, 2>{1.25, 1.5}}}, 1.5, B, both);
        // x_1 = t: it passes the offset only after the window, or at its last time alone
        const Zonotope one(Tensor({1.0}), Tensor({{0.0}}));
        for (const double d : {0.499, 0.75}) {
            aux_verify("ramp " + std::to_string(d), Tensor::zeros({2, 2}), std::nullopt,
                       aux_box({0.0, 0.0}, 0.0),
                       {{{1, 0}, d, true, std::array<double, 2>{0.25, 0.5}}}, 1.0,
                       Tensor({{1.0}, {0.0}}), one);
        }
        aux_verify("weighted window", Tensor({{-1.0, 8.0}, {0.0, -1.0}}), std::nullopt,
                   Zonotope(Tensor({1.0, 1.0}), Tensor::zeros({0, 2})),
                   {{{1, 0}, 3.55, true, std::array<double, 2>{0.5, 18.0}}}, 20.0, std::nullopt,
                   std::nullopt, true);
    });
    test::oracle::run("linearSys.verifySupportFunc", [&](test::oracle::Random &) {
        // flags and falsifications at the edges of a window that ends inside a step
        aux_edge_cases("windowed",
                       {turn, B, moving, both, {0.6, -0.8}, 1.5, std::array<double, 2>{0.33, 0.9}});
    });
}


// Unseen states -----------------------------------------------------------------------------------

/// Rows that see some states or none: the oracle gets the whole system and cuts it itself. A row
/// without a state is violated, holds or sits on the boundary, in a window and after it.
void unseen_states() {
    const Tensor A({{-0.25, 2.0, 0.0}, {-2.0, -0.25, 0.0}, {0.5, 0.25, -1.0}}),
        B({{1.0}, {0.5}, {0.25}}), C({{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    const Zonotope R0 = aux_box({1.0, 0.25, 4.0}, 0.125);
    const Zonotope U(Tensor({0.2}), Tensor({{0.25}}));
    test::oracle::run("linearSys.verifySupportFunc", [&](test::oracle::Random &) {
        for (const double d : {0.4, 1.2, 1.6}) {
            aux_verify("unseen " + std::to_string(d), A, C, R0, {{{1, 0}, d, true}}, 1.5, B, U);
        }
        for (const double d : {-0.5, 0.0, 0.5}) {
            const std::string name = "no state " + std::to_string(d);
            aux_verify(name, A, C, R0, {{{0, 1}, d, true}}, 1.5, B, U);
            // on the boundary a seen row would be refined to the smallest step
            if (d != 0) {
                aux_verify(name + " seen too", A, C, R0, {{{0, 1}, d, true}, {{1, 0}, 3.0, true}},
                           1.5, B, U);
            }
            aux_verify(name + " late", A, C, R0,
                       {{{0, 1}, d, true, std::array<double, 2>{0.5, 1.0}}}, 1.5, B, U);
        }
    });
}


// State kept between the passes -------------------------------------------------------------------

/// Several passes where the rows are verified in different ones, with an input; then the runs with
/// a weight, taken where an error hides a distance, on either side.
void kept_between_passes() {
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        const Tensor A = aux_chain(4, 1.0), B({{0.0}, {0.0}, {0.0}, {1.0}});
        const Zonotope R0 = aux_box({1.0, 0.5, 0.0, 0.0}, 0.05);
        const Zonotope U(Tensor({0.05}), Tensor({{0.025}}));
        alg::ReachAvoidSupportFunction coarse;
        coarse.steps = 4;
        // the first row is clear at once, the second needs smaller steps near its peak
        double low = 0, high = 2;
        for (int i = 0; i < 12; ++i) {
            const double d = 0.5 * (low + high);
            const VerifyResult r = LinearSys(A, B).verify(
                {R0, U, 4.0},
                {Specification::safe_set(test::halfspace(test::column({0, 0, 0, 1}), d))}, coarse);
            (r.verified ? high : low) = d;
        }
        aux_verify("two rows in passes", A, std::nullopt, R0,
                   {{{1, 0, 0, 0}, 1.5, true}, {{0, 0, 0, 1}, high + 1e-3, true}}, 4.0, B, U, false,
                   lean::VerifyStepGrid{4, 0.25});
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // the shear's errors grow like e^{7 t}: they hide a distance from above and from below
        const Tensor A({{-1.0, 8.0}, {0.0, -1.0}});
        const Zonotope R0(Tensor({1.0, 1.0}), Tensor::zeros({0, 2}));
        aux_verify("shear long, held", A, std::nullopt, R0, {{{1, 0}, 3.55, true}}, 20.0,
                   std::nullopt, std::nullopt, true);
        aux_verify("shear long, violated late", A, std::nullopt, R0, {{{-1, 0}, -1e-6, true}}, 20.0,
                   std::nullopt, std::nullopt, true);
    });
}


// The first coordinate ----------------------------------------------------------------------------

/// One state alone overflows the matrices of a step or needs small steps, first or second.
void first_coordinate() {
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        const Zonotope R0 = aux_box({1.0, 1.0}, 0.0625);
        aux_verify("overflowing first", Tensor({{800.0, 0.0}, {0.0, -1.0}}), std::nullopt, R0,
                   {{{1, 1}, 100.0, true}}, 1.0);
        aux_verify("overflowing second", Tensor({{-1.0, 0.0}, {0.0, 800.0}}), std::nullopt, R0,
                   {{{1, 1}, 100.0, true}}, 1.0);
        for (const double d : {2.2, 1.9}) {
            aux_verify("stiff first", Tensor({{-200.0, 0.0}, {0.0, 0.1}}), std::nullopt, R0,
                       {{{1, 1}, d, true}}, 1.0);
            aux_verify("stiff second", Tensor({{0.1, 0.0}, {0.0, -200.0}}), std::nullopt, R0,
                       {{{1, 1}, d, true}}, 1.0);
        }
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // first: a wrong log norm (the first row, with its off-diagonal) fails before later cases stall
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        const Zonotope R0(Tensor({1.0, 1.0}), Tensor::zeros({0, 2}));
        aux_verify("log norm", Tensor({{0.5, 0.25}, {0.25, -3.0}}), std::nullopt, R0,
                   {{{1, 0}, 100.0, true}}, 0.5);
    });
    test::oracle::run("linearSys.expBall", [](test::oracle::Random &rnd) {
        for (const int64_t n : {2, 3, 5}) {
            for (const double dt : {0.01, 0.25, 2.0}) {
                aux_ball("n" + std::to_string(n) + " dt" + std::to_string(dt),
                         rnd.matrix(n, n) - Tensor::eye(n) * 2.0, dt);
            }
        }
        // dense products by blocks: a single last row, and more terms than one block has
        aux_ball("n7", rnd.matrix(7, 7) - Tensor::eye(7) * 2.0, 2.0);
        if (test::long_tier()) {
            aux_ball("n67", rnd.matrix(67, 67) * 0.125 - Tensor::eye(67), 0.25);
        }
        aux_ball("chain", aux_chain(6, 3.0), 0.4);
        aux_ball("stiff", Tensor({{-1000.0, 1.0}, {0.0, -0.5}}), 0.125);
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        const Tensor A = aux_chain(4, 1.0);
        const Zonotope R0 = aux_box({1.0, 0.5, 0.0, 0.0}, 0.05);
        const std::vector<double> last{0, 0, 0, 1};
        // the last cell peaks at 0.22034 near t = 2.8: the closer the bound, the more passes
        aux_verify("one pass", A, std::nullopt, R0, {{last, 0.221, true}}, 4.0);
        aux_verify("two passes", A, std::nullopt, R0, {{last, 0.2205, true}}, 4.0);
        // long: the deeper passes
        if (test::long_tier()) {
            aux_verify("three passes", A, std::nullopt, R0, {{last, 0.220345, true}}, 4.0);
            aux_verify("four passes", A, std::nullopt, R0, {{last, 0.220336, true}}, 4.0);
        }
        aux_verify("falsified", A, std::nullopt, R0, {{last, 0.2203, true}}, 4.0);
        // the touching start never verifies; the step shrinks below 1e-12
        aux_verify("touching", A, std::nullopt, R0, {{{1, 0, 0, 0}, 1.05, true}}, 2.0);
        aux_verify("unsafe at the start", A, std::nullopt, R0, {{{-1, 0, 0, 0}, -0.3, false}}, 3.0);
        aux_verify("unsafe later", A, std::nullopt, R0, {{{-1, 0, 0, 0}, -0.4, false}}, 3.0);
        // the first row is verified at once, the second in the next pass: each keeps its flags
        aux_verify("two rows", A, std::nullopt, R0,
                   {{{1, 0, 0, 0}, 1.2, true}, {last, 0.2205, true}}, 4.0);
        aux_verify("output", A, Tensor({{0.5, 0.5, 0.0, 0.0}}), R0, {{{1}, 0.85, true}}, 3.0);
        // a small growth (mu > 0, so a growth bound above 1)
        aux_verify("growing", A + Tensor::eye(4) * 0.05, std::nullopt, R0, {{last, 0.26, true}},
                   4.0);
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // other steps than the default, from exact ones to CORA's 100 and 0.2
        const Tensor A = aux_chain(4, 1.0) + Tensor::eye(4) * 0.05, turn({{0.0, 1.0}, {-1.0, 0.0}});
        // long: all the grids
        std::vector<lean::VerifyStepGrid> grids{{7, 0.75}};
        if (test::long_tier()) {
            grids = {{1, 0.5}, {7, 0.75}, {64, 0.125}, {100, 0.375}, {100, 0.2}};
        }
        for (const lean::VerifyStepGrid &grid : grids) {
            const std::string at = " steps " + std::to_string(grid.steps);
            const auto run = [&](const std::string &name, const Tensor &M, const Zonotope &R0,
                                 const std::vector<double> &a, double d, double t_final) {
                aux_verify(name + at, M, std::nullopt, R0, {{a, d, true}}, t_final, std::nullopt,
                           std::nullopt, false, grid);
            };
            const Zonotope X0 = aux_box({1.0, 0.5, 0.0, 0.0}, 0.05), Y0 = aux_box({0.6, 0.8}, 0.01);
            // long: the chain takes the most time of these
            if (test::long_tier()) {
                run("chain", A, X0, {0, 0, 0, 1}, 0.26, 4.0);
            }
            run("undamped close", turn, Y0, {1, 0}, 1.0145, 3.7);
            run("undamped hit", turn, Y0, {1, 0}, 1.0, 3.7);
        }
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // mu T > 1: the undamped oscillator (its norm stays), an unstable one, a saddle; x_1 <= d
        const Zonotope R0 = aux_box({0.6, 0.8}, 0.01);
        const auto run = [&](const std::string &name, const Tensor &A, double d, double t_final,
                             const std::optional<Tensor> &B = std::nullopt,
                             const std::optional<Zonotope> &U = std::nullopt) {
            aux_verify(name, A, std::nullopt, R0, {{{1, 0}, d, true}}, t_final, B, U);
        };
        const Tensor turn({{0.0, 1.0}, {-1.0, 0.0}}), turn5({{0.0, 1.0}, {-25.0, 0.0}});
        for (const double t_final : {2.0, 3.7, 12.0, 25.0}) {
            const std::string at = " T" + std::to_string(int(t_final));
            run("undamped" + at, turn, 1.03, t_final);
            run("undamped close" + at, turn, 1.0145, t_final);
            run("undamped hit" + at, turn, 1.0, t_final);
            run("stiff hit" + at, turn5, 0.61, t_final);
        }
        const Tensor spiral = turn + Tensor::eye(2) * 0.1, saddle({{0.0, 1.0}, {1.0, 0.0}});
        run("unstable", spiral, 5.0, 12.0);
        run("unstable hit", spiral, 2.0, 12.0);
        run("saddle", saddle, 80.0, 4.5);
        run("saddle hit", saddle, 60.0, 4.5);
        // with an input
        const Zonotope U(Tensor({0.1}), Tensor({{0.05}}));
        const Tensor B({{0.0}, {1.0}});
        run("undamped input", turn, 1.8, 12.0, B, U);
        run("undamped input hit", turn, 1.0, 12.0, B, U);
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // the log norm leaves these undecided; x_1 <= d on both sides of the largest value
        const Zonotope R0 = aux_box({1.0, 1.0}, 0.0625);
        const auto run = [&](const std::string &name, const Tensor &A, double peak, double t_final,
                             const std::optional<Tensor> &B = std::nullopt,
                             const std::optional<Zonotope> &U = std::nullopt) {
            aux_verify(name + " holds", A, std::nullopt, R0, {{{1, 0}, 1.05 * peak, true}}, t_final,
                       B, U, true);
            aux_verify(name + " violated", A, std::nullopt, R0, {{{1, 0}, 0.95 * peak, true}},
                       t_final, B, U, true);
        };
        run("integrator", Tensor({{0.0, 1.0}, {0.0, 0.0}}), 107.3125, 100.0);
        run("shear", Tensor({{-1.0, 8.0}, {0.0, -1.0}}), 3.55, 20.0);
        run("growing shear", Tensor({{8.0, 50.0}, {0.0, -1.0}}), 6.19e7, 2.0);
        run("turn with an input", Tensor({{0.0, 1.0}, {-1.0, 0.0}}), 7.0, 40.0,
            Tensor({{0.0}, {1.0}}), Zonotope(Tensor({0.1}), Tensor({{0.05}})));
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // y = 3e307 violates y <= 0, y = -3e307 satisfies it
        aux_overflow("violated, Inf first", {-1.5e308, -1.5e308, 1.7e308, 1.6e308}, false);
        aux_overflow("violated, -Inf first", {1.6e308, 1.7e308, -1.5e308, -1.5e308}, true);
        aux_overflow("satisfied, -Inf first", {1.5e308, 1.5e308, -1.7e308, -1.6e308}, true);
        aux_overflow("satisfied, Inf first", {-1.6e308, -1.7e308, 1.5e308, 1.5e308}, false);
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // x_1 - x_2 <= 2^-30 of a point that does not move: the upper distances are rounding errors
        const Zonotope R0(Tensor({1.0, 1.0}), Tensor::zeros({0, 2}));
        aux_verify("cancelling", Tensor({{-1.0, 1.0}, {1.0, -1.0}}), std::nullopt, R0,
                   {{{1, -1}, std::ldexp(1.0, -30), true}}, 1.0);
    });
    test::oracle::run("linearSys.energyGrowth", [](test::oracle::Random &) {
        const std::vector<double> m{1.0, 2.0, 1.0, 3.0};
        aux_energy("beam 3", aux_beam(3, 100.0, m, 0.1, 0.01, 1), 1.0);
        aux_energy("beam 4 no input", aux_beam(4, 50.0, m, 0.05, 0.02, 0), 2.0);
        aux_energy("beam 2 two inputs", aux_beam(2, 1e4, {1.0}, 1.0, 1e-3, 2), 0.01);
        aux_energy("undamped", aux_beam(3, 10.0, m, 0.0, 0.0, 1), 1.0); // rate check fails
        // one ulp off the form, and no positions at all: no weight
        Tensor off = aux_beam(3, 100.0, m, 0.1, 0.01, 1);
        std::vector<double> a = off.data();
        a[3] = std::nextafter(1.0, 2.0);
        aux_energy("one ulp off", Tensor::from_data(a, {7, 7}), 1.0);
        aux_energy("heat", aux_chain(4, 1.0), 1.0);
        // couplings over factors of 2 meet the boundary of the check of the flow condition
        for (int k = 1; k <= 45; ++k) {
            aux_energy("skewed 2^-" + std::to_string(k), aux_skewed(std::ldexp(1.0, -k)), 4.0);
        }
        // a negative stiffness: the weight is indefinite
        aux_energy("negative stiffness",
                   Tensor({{0.0, 0.0, 1.0, 0.0},
                           {0.0, 0.0, 0.0, 1.0},
                           {-1.0, 2.0, -1.0, 0.0},
                           {2.0, -1.0, 0.0, -1.0}}),
                   4.0);
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // long: a beam grows in no log norm; its energy weight bounds the growth
        if (test::long_tier()) {
            const Tensor A = aux_beam(3, 100.0, {1.0, 2.0, 1.0}, 0.1, 0.01, 1);
            std::vector<double> c(7, 0.0);
            c[6] = 1.0;
            std::vector<double> G(7, 0.0);
            G[0] = 0.01;
            const Zonotope R0(Tensor::from_data(c, {7}), Tensor::from_data(G, {1, 7}));
            const std::vector<double> mid{0, 0, 1, 0, 0, 0, 0};
            aux_verify("beam falsified", A, std::nullopt, R0, {{mid, 0.005, true}}, 1.0);
            aux_verify("beam verified", A, std::nullopt, R0, {{mid, 0.2, true}}, 1.0);
        }
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // two masses pushed by a constant and a varying force on the last velocity (CBF's form)
        const Tensor A({{0.0, 0.0, 1.0, 0.0},
                        {0.0, 0.0, 0.0, 1.0},
                        {-2.0, 1.0, -0.1, 0.0},
                        {1.0, -2.0, 0.0, -0.1}});
        const Tensor I = Tensor::eye(4);
        const Zonotope R0(Tensor::from_data({0, 0, 0, 0}, {4}), A.zeros_like({0, 4}));
        const Zonotope U(Tensor::from_data({0, 0, 0, 0.5}, {4}),
                         Tensor::from_data({0, 0, 0, 0.3}, {1, 4}));
        const std::vector<double> first{1, 0, 0, 0};
        aux_verify("forced verified", A, std::nullopt, R0, {{first, 0.05, true}}, 1.0, I, U);
        aux_verify("forced falsified", A, std::nullopt, R0, {{first, 0.01, true}}, 1.0, I, U);
        // a constant force only, a varying one only
        const Zonotope Uc(U.center(), A.zeros_like({0, 4}));
        aux_verify("constant force", A, std::nullopt, R0, {{first, 0.05, true}}, 1.0, I, Uc);
        const Zonotope Uv(A.zeros_like({4}), U.generators());
        aux_verify("varying force", A, std::nullopt, R0, {{first, 0.05, true}}, 1.0, I, Uv);
        // two inputs through a dense B, an initial box, a safe band of an output (ISS's form)
        const Tensor B({{0.0, 0.0}, {0.0, 0.0}, {0.5, -0.25}, {0.125, 0.75}});
        const Zonotope U2(Tensor::from_data({0.1, -0.1}, {2}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
        const Zonotope X0 = aux_box({0.01, 0, 0, 0}, 0.01);
        const Tensor C({{0.0, 1.0, 0.0, 0.0}});
        aux_verify("band verified", A, C, X0, {{{1}, 0.2, true}, {{-1}, 0.2, true}}, 1.0, B, U2);
        aux_verify("band falsified", A, C, X0, {{{1}, 0.05, true}, {{-1}, 0.05, true}}, 1.0, B, U2);
        // long: the peak at the horizon (falsified in the fourth pass), the band and a beam
        if (test::long_tier()) {
            aux_verify("forced four passes", A, std::nullopt, R0, {{first, 0.028, true}}, 1.0, I,
                       U);
            aux_verify("band three passes", A, C, X0, {{{1}, 0.0515, true}, {{-1}, 0.0515, true}},
                       1.0, B, U2);
            // a beam of three masses with its force through B
            const Tensor Ab = aux_beam(3, 100.0, {1.0, 2.0, 1.0}, 0.1, 0.01, 0);
            std::vector<double> b(6, 0.0);
            b[5] = 1.0;
            const Zonotope Ub(Tensor::from_data({0.4}, {1}), Tensor::from_data({0.2}, {1, 1}));
            const Zonotope Rb(A.zeros_like({6}), A.zeros_like({0, 6}));
            const std::vector<double> mid{0, 1, 0, 0, 0, 0};
            aux_verify("beam forced verified", Ab, std::nullopt, Rb, {{mid, 0.02, true}}, 1.0,
                       Tensor::from_data(b, {6, 1}), Ub);
            aux_verify("beam forced falsified", Ab, std::nullopt, Rb, {{mid, 0.001, true}}, 1.0,
                       Tensor::from_data(b, {6, 1}), Ub);
        }
    });
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) {
        // one case of each kind of state that the row sees or not; the long tier takes all sizes
        const Zonotope X0(Tensor({1.0, 0.0}), Tensor::zeros({0, 2}));
        const Tensor A({{-1.0, 0.0}, {0.0, 58.0}}), far({{-1.0, 0.0}, {0.0, 800.0}});
        // a growing state that the row does not see; at 800 its e^{tA} overflows to NaN
        aux_verify("beside growth 58", A, std::nullopt, X0, {{{1, 0}, 1.01, true}}, 1.0);
        aux_verify("beside growth 800", far, std::nullopt, X0, {{{1, 0}, 1.01, true}}, 1.0);
        // read by the output, but not by the halfspace
        aux_verify("seen through C", A, Tensor({{0.5, 0.0}, {1.0, 1.0}}), X0,
                   {{{1, 0}, 0.51, true}}, 1.0);
        // x_1 reads x_2: seen through the derivative, a third state not at all
        const Tensor chain({{-1.0, 1.0, 0.0}, {0.0, -1.0, 0.0}, {1.0, 0.0, 58.0}});
        aux_verify("seen through a derivative", chain, std::nullopt,
                   aux_box({0.0, 1.0, 0.0}, 0.0625), {{{1, 0, 0}, 0.4, true}}, 2.0);
    });
    // flags and falsifications one unit in the last place decides, the passes, the first state
    knife_edges();
    time_windows();
    unseen_states();
    kept_between_passes();
    first_coordinate();
    if (test::long_tier()) {
        all_visible_sizes();
    }
    return test::finish("lean linearSys verify support");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

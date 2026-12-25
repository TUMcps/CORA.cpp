// test_lean_nonlinear_sys_poly_adaptive - poly-adaptive against CORALean's reachPolyAdaptiveFloat
//
// The ops nonlinearSys.linReachPolyAdaptivePass and nonlinearSys.reachPolyAdaptive at nearest: one
// pass, one step and whole runs on the van der Pol oscillator with an input, a quadratic system
// of two states whose third-order tensor is empty, with an input set of no generators, a
// system without an input and one that is nonlinear in its input. The sets over and at the end of
// every step are compared as sets, bit for bit (center, generators in their order, exponents,
// independent generators), up to the factors that no generator reads, which CORA.cpp drops after a
// reduction, to the zero independent generators, which it drops from a sum, and to the
// identifiers, which the oracle does not report. The values the tuning reads
// (xs, A, the zero generators, the true error, the radius of the solutions of the errors) and the
// step sizes are the oracle's bit for bit too. The runs with a small ratio of independent to
// dependent part and a small order of the dependent generators restructure and reduce them.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       12-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/reach_adaptive.m
// ORACLE: contDynamics/@nonlinearSys/linReach_adaptive.m
// ORACLE: contDynamics/@nonlinearSys/reach_adaptive.m
// ORACLE: contDynamics/@nonlinearSys/private/priv_abstractionError_adaptive.m
// ORACLE: contDynamics/@nonlinearSys/private/priv_precompStatError_adaptive.m
// ORACLE: contSet/@polyZonotope/private/priv_reduceAdaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "global/exact_time.h"
#include "oracle_testing.h"
#include "small_systems.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

NonlinearSys van_der_pol() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1);
}

/// The input enters in a product with a state and squared, so the Hessian has entries in it.
NonlinearSys input_product() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], -x[0] - 0.5 * x[1] + u[0] * x[0] + 0.25 * u[0] * u[0]};
        },
        2, 1);
}

/// As quadratic, without an input.
NonlinearSys autonomous() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{x[1], -x[0] - 0.5 * x[1] + 0.25 * x[0] * x[0]};
        },
        2, 0);
}

NonlinearSys quadratic() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{-x[0] + 0.5 * x[1] * x[1],
                                     -x[1] + 0.3 * x[0] * x[0] - 0.2 * x[0] * x[1]};
        },
        2, 1);
}

/// A system with its start set, input set, step size, the horizon of the run and whether its
/// third derivatives vanish.
struct Case {
    const char *name;
    NonlinearSys sys;
    Zonotope R;
    std::optional<Zonotope> U;
    double dt, run;
    bool empty;
};

std::vector<Case> cases() {
    return {{"van der Pol", van_der_pol(),
             Zonotope(Tensor({1.75, 1.25}), Tensor({{0.03125, 0.0}, {0.0, 0.03125}})),
             Zonotope(Tensor({0.0}), Tensor({{0.015625}})), 1.0 / 1024, 0.02, false},
            {"quadratic", quadratic(),
             Zonotope(Tensor({1.0, 0.5}), Tensor({{0.05, 0.0}, {0.0, 0.05}})),
             Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})), 0.002, 0.05, true},
            {"autonomous", autonomous(),
             Zonotope(Tensor({0.5, 0.25}), Tensor({{0.03125, 0.0}, {0.0, 0.03125}})), std::nullopt,
             0.002, 0.05, true},
            {"input product", input_product(),
             Zonotope(Tensor({1.0, 0.5}), Tensor({{0.05, 0.0}, {0.0, 0.05}})),
             Zonotope(Tensor({0.5}), Tensor({{0.25}})), 0.002, 0.02, true}};
}

/// The set without the factors that no generator reads: CORA.cpp drops them after a reduction.
PolyZonotope aux_used_factors(const PolyZonotope &Z) {
    const Exponents &E = Z.exponents();
    std::vector<std::size_t> used;
    for (std::size_t k = 0; k < Z.ids().size(); ++k) {
        if (std::any_of(E.begin(), E.end(), [k](const auto &col) { return col[k] != 0; })) {
            used.push_back(k);
        }
    }
    Exponents out;
    for (const std::vector<int> &col : E) {
        std::vector<int> c;
        c.reserve(used.size());
        for (const std::size_t k : used) {
            c.push_back(col[k]);
        }
        out.push_back(std::move(c));
    }
    std::vector<int64_t> id;
    id.reserve(used.size());
    for (const std::size_t k : used) {
        id.push_back(Z.ids()[k]);
    }
    return {Z.center(),     Z.generators(), Z.independent_generators(),
            std::move(out), std::move(id),  cora::sets::detail::Verbatim{}};
}

/// The set without its zero independent generators: the oracle keeps the structural ones of the
/// zonotopes it adds, CORA.cpp drops them.
PolyZonotope aux_nonzero_independent(const PolyZonotope &Z) {
    const std::vector<double> gi = Z.independent_generators().data();
    const std::size_t n = std::size_t(Z.dim()), q = gi.size() / n;
    std::vector<double> kept;
    for (std::size_t l = 0; l < q; ++l) {
        if (std::any_of(gi.begin() + std::ptrdiff_t(l * n),
                        gi.begin() + std::ptrdiff_t((l + 1) * n),
                        [](double v) { return v != 0; })) {
            kept.insert(kept.end(), gi.begin() + std::ptrdiff_t(l * n),
                        gi.begin() + std::ptrdiff_t((l + 1) * n));
        }
    }
    const auto N = static_cast<int64_t>(n), Q = static_cast<int64_t>(kept.size() / n);
    return {Z.center(),
            Z.generators(),
            Q > 0 ? Tensor::like(Z.center(), kept, {Q, N}) : Z.center().zeros_like({0, N}),
            Z.exponents(),
            Z.ids(),
            cora::sets::detail::Verbatim{}};
}

/// The set of CORA.cpp is the oracle's, bit for bit, up to unused factors, zero independent
/// generators and identifiers.
bool aux_same_set(const std::string &what, const PolyZonotope &mine,
                  const lean::PolyZonotope &theirs) {
    return test::oracle::agree(
        what, aux_nonzero_independent(aux_used_factors(mine)),
        lean::PolyZonotope(aux_nonzero_independent(aux_used_factors(theirs.gather()))), true);
}

/// The values agree exactly.
bool aux_equal(const cora::Tensor &a, const std::vector<double> &b) { return a.data() == b; }

/// One run of poly-adaptive against the oracle's: every step size, set over a step and set at
/// the end.
void aux_compare_run(const std::string &b, const Case &c, const alg::PolynomializationAdaptive &alg,
                     double t_final) {
    const ReachSet<PolyZonotope> mine =
        c.sys.reach({.initial_set = PolyZonotope(c.R), .input_set = c.U, .t_final = t_final}, alg);
    const lean::PolyAdaptiveRun theirs = lean::NonlinearSys(c.sys).reach_poly_adaptive(
        PolyZonotope(c.R), c.U, t_final, 1000000, alg, c.empty);
    std::cerr << b << ": " << mine.time_interval.size() << " vs " << theirs.steps.size()
              << " steps\n";
    test::check(mine.time_interval.size() == theirs.steps.size() &&
                    theirs.time_interval.size() == theirs.steps.size(),
                b + ": the number of steps");
    // every step: its time, the exact sum of the step sizes, and its set
    ExactTime t;
    for (std::size_t k = 0; k < theirs.time_interval.size() && k < mine.time_interval.size(); ++k) {
        t = t + theirs.steps[k];
        const std::string step = b + " step " + std::to_string(k + 1);
        test::check(mine.time[k + 1] == t.nearest(), step + ": the time");
        test::check(
            aux_same_set(step + " over the step", mine.time_interval[k], theirs.time_interval[k]),
            step + ": the set over the step");
    }
    test::check(aux_same_set(b + " end", mine.time_point.back(), theirs.time_point),
                b + ": the set at the end");
}

/// The first `steps` steps of one run of poly-adaptive against the oracle's.
void aux_compare_first(const std::string &b, const test::small_systems::Small &c, std::size_t steps,
                       bool empty) {
    alg::PolynomializationAdaptive alg;
    alg.taylor_terms = 6;
    const NonlinearSys sys = c.sys();
    const ReachSet<PolyZonotope> mine = sys.reach(
        {.initial_set = PolyZonotope(c.start()), .input_set = c.input(), .t_final = c.horizon},
        alg);
    const lean::PolyAdaptiveRun theirs = lean::NonlinearSys(sys).reach_poly_adaptive(
        PolyZonotope(c.start()), c.input(), c.horizon, int(steps), alg, empty);
    test::check(theirs.steps.size() == steps && mine.time_interval.size() >= steps, b + ": steps");
    ExactTime t;
    for (std::size_t k = 0; k < theirs.time_interval.size() && k < mine.time_interval.size(); ++k) {
        t = t + theirs.steps[k];
        const std::string step = b + " step " + std::to_string(k + 1);
        test::check(mine.time[k + 1] == t.nearest(), step + ": the time");
        test::check(
            aux_same_set(step + " over the step", mine.time_interval[k], theirs.time_interval[k]),
            step + ": the set over the step");
    }
}

/// Systems on which a choice of the tuning shows within a few steps.
void aux_choices() {
    using test::small_systems::Term;
    // cubic: the bisection of the gain
    aux_compare_first("gain",
                      {{1, 1},
                       {-1.25, 1.25},
                       {0x1p-4, 0x1p-4},
                       {{{-1.5, Term::aab, 0, 0}}, {{-0.75, Term::aab, 0, 0}}},
                       0,
                       0,
                       0x1p-2},
                      2, false);
    // quadratic: the third derivatives vanish, the orders lose one at the second step
    aux_compare_first("third order",
                      {{1, 1},
                       {0.375, 0.75},
                       {0x1p-8, 0x1p-8},
                       {{{1.0, Term::a, 0}}, {{0.125, Term::aa, 0}, {1.375, Term::a, 1}}},
                       1,
                       0,
                       0x1p-2},
                      1, true);
    // the gain runs over all dimensions, not those of the least order
    aux_compare_first("mask",
                      {{1, 1},
                       {-1.125, -1},
                       {0x1p-8, 0x1p-8},
                       {{{-1.75, Term::aab, 0, 1}}, {{0.75, Term::a, 0}}},
                       0,
                       0,
                       0x1p-2},
                      7, false);
    // states of scales 2^8 and 2^-4: how much the orders lose
    aux_compare_first("orders lost",
                      {{0x1p8, 0x1p-4},
                       {1.5, 1},
                       {0x1p-2, 0x1p-2},
                       {{{-1.25, Term::a, 0}, {0.25, Term::a, 1}},
                        {{-1.0, Term::a, 0}, {1.375, Term::a, 0}, {-1.25, Term::au, 0}}},
                       1,
                       0x1p-7,
                       0x1p-3},
                      12, true);
    // the radius of the start set, not that of the last set over a step, tunes the step size: with
    // third derivatives at the second step, without them at the third
    aux_compare_first("radius",
                      {{1, 1},
                       {1.5, 0.625},
                       {0x1p-6, 0x1p-6},
                       {{{-1.125, Term::aab, 0, 0}, {0.5, Term::aa, 0}}, {{1.0, Term::aab, 0, 1}}},
                       0,
                       0,
                       0x1p-2},
                      3, false);
    aux_compare_first("radius, quadratic",
                      {{1, 1},
                       {1.25, 1.125},
                       {0x1p-5, 0x1p-3},
                       {{{-1.25, Term::aa, 1}}, {{-1.75, Term::ab, 1, 1}}},
                       0,
                       0,
                       0x1p-2},
                      4, true);
}

/// The body at nearest on the default backend, for the oracle op `op` (skipped if it lacks it).
template <class F>
void aux_run(const std::string &op, F body) {
    if (!test::oracle::serves(op)) {
        return;
    }
    test::oracle::op_name() = op;
    const lean::DTypeScope dtype("nearest");
    body();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    // the fixture's Taylor order and fuel: the oracle keeps every generator and is slow
    alg::PolynomializationAdaptive alg;
    alg.taylor_terms = 6;
    alg.fuel = 20;

    // one pass: the values the tuning reads, then the sets
    aux_run("nonlinearSys.linReachPolyAdaptivePass", [&] {
        // both systems from the same start set, input set and step size
        for (Case &c : cases()) {
            const lean::NonlinearSys oracle(c.sys);
            const std::optional<Zonotope> &U = c.U;
            const std::vector<double> adm(std::size_t(c.sys.dim()), 0.0);
            const std::string b = c.name;
            // the pass of both, from the admissible error 0
            const auto mine =
                priv_lin_reach_poly_adaptive_pass(c.sys, U, alg, c.dt, PolyZonotope(c.R), adm);
            const auto theirs = oracle.lin_reach_poly_adaptive_pass(
                U, PolyZonotope(c.R), c.dt, priv_column(c.R.center().expand_dims(-1), adm), alg,
                c.empty);
            test::check(mine.has_value() && theirs.has_value(), b + ": both converge");
            if (!mine || !theirs) {
                continue;
            }
            test::check(test::oracle::agree(b + " xs",
                                            priv_column(c.R.center().expand_dims(-1), mine->xs),
                                            lean::Tensor(theirs->xs)),
                        b + ": xs agrees with the oracle's");
            test::check(test::oracle::agree(b + " A", mine->A, lean::Tensor(theirs->A)),
                        b + ": A agrees with the oracle's");
            std::vector<bool> gzero(mine->gzero.begin(), mine->gzero.end());
            test::check(gzero == theirs->g_zero, b + ": the zero generators of the error");
            // the errors the tuning reads, then the two sets
            test::check(aux_equal(theirs->true_error, mine->true_error), b + ": the true error");
            test::check(aux_equal(theirs->abstrerr, mine->abstrerr),
                        b + ": the radius of the solutions of the errors");
            test::check(aux_same_set(b + " pass over", mine->Rti, theirs->time_interval),
                        b + ": the set over the step");
            test::check(aux_same_set(b + " pass end", mine->Rtp, theirs->time_point),
                        b + ": the set at the end of the step");
        }
    });

    // one step, then whole runs
    aux_run("nonlinearSys.reachPolyAdaptive", [&] {
        aux_choices();
        for (const Case &c : cases()) {
            const std::string b = c.name;
            aux_compare_run(b + ", one step", c, alg, c.dt / 16);
            aux_compare_run(b + ", run", c, alg, c.run);
            // restructured at once, and the dependent generators reduced to the order 2
            alg::PolynomializationAdaptive small = alg;
            small.max_poly_zono_ratio = 1e-6;
            small.max_dep_gen_order = 2;
            aux_compare_run(b + ", restructured", c, small, c.run);
        }
    });
    return test::finish("lean nonlinear_sys poly adaptive");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_lean_nonlinear_sys_diff - Expr::diff's trees in the steps of reach against the oracle
//
// A total dynamics without a division keeps the trees of Expr::diff (priv_make_model); CORALean
// takes only f and differentiates it itself (DynExpr.diff, hasDerivAt_eval_line). The sets of one
// step of lin, region and loop, are the oracle's bit for bit at nearest, so the value, the
// Jacobians at the expansion point and the Hessians over the window of CORA.cpp's trees are
// CORALean's: on sums, differences, products, negations, powers up to 5 (from 4 on enclosed factor
// by factor), sin, cos, exp and constants that fold.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build
// CORA.cpp: coracpp/expr/diff
// ORACLE: coracpp/nonlinearSys/derivative_rules

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// sin, cos, exp, a negation and constants that fold (0.5 * 4, x - 0, 1 * x).
NonlinearSys elementary() {
    return NonlinearSys(
        [](const Vars &x, const Vars &u) {
            return Vars{sin(x[1]) + Expr(0.5) * Expr(4.0) * x[0] - Expr(0.0),
                        -(cos(x[0]) * exp(x[1] * -0.25)) + Expr(1.0) * u[0]};
        },
        2, 1);
}

/// Powers 2, 3 and 4 and products; the second derivatives of x^4 are x^2.
NonlinearSys powers() {
    return NonlinearSys(
        [](const Vars &x, const Vars &u) {
            return Vars{x[1] - pow(x[0], 3) * 0.125, pow(x[0], 4) * -0.0625 + x[1] * x[0] + u[0]};
        },
        2, 1);
}

/// A fifth power under sin and exp: enclosed factor by factor, derivatives of pow(x, 5).
NonlinearSys fifth() {
    return NonlinearSys(
        [](const Vars &x, const Vars &) {
            return Vars{sin(pow(x[1], 5) * 0.0625), exp(pow(x[0], 2) * -0.5) - x[1]};
        },
        2, 0);
}

Zonotope start() { return {Tensor({1.5, 0.5}), Tensor({{0x1p-6, 0.0}, {0.0, 0x1p-6}})}; }

/// One step of both, the region and the loop: the sets and the loop's error bit for bit.
void aux_step(const std::string &name, const NonlinearSys &sys, double dt) {
    const std::optional<Zonotope> U =
        sys.input_dim() > 0 ? std::optional<Zonotope>(Zonotope(Tensor({0.0}), Tensor({{0x1p-6}})))
                            : std::nullopt;
    for (const alg::ErrorBound bound : {alg::ErrorBound::region, alg::ErrorBound::loop}) {
        const bool loop = bound == alg::ErrorBound::loop;
        const std::string tag = name + (loop ? " loop" : " region");
        alg::Linearization alg;
        alg.time_step = dt;
        alg.taylor_terms = 4;
        alg.zonotope_order = 50;
        alg.linear_step = alg::LinearStep::coralean;
        alg.error_bound = bound;
        // the oracle differentiates f itself
        const std::optional<lean::LinReachResult> theirs = lean::NonlinearSys(sys).lin_reach(
            U ? std::optional<lean::Zonotope>(lean::Zonotope(*U)) : std::nullopt,
            lean::Zonotope(start()), alg, std::nullopt, loop);
        test::check(theirs.has_value(), tag + ": the oracle steps");
        if (!theirs) {
            continue;
        }
        const NonlinearStep mine = sys.init_reach(start(), U, alg);
        oracle::check(tag + " time interval", mine.time_interval, theirs->time_interval);
        oracle::check(tag + " time point", mine.time_point, theirs->time_point);
        if (loop) {
            oracle::check(tag + " error", mine.error, *theirs->abstrerr);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nonlinearSys.linReach", [&](oracle::Random &) {
        aux_step("sin, cos, exp", elementary(), 0x1p-7);
        aux_step("powers 3 and 4", powers(), 0x1p-7);
        aux_step("sin of x^5", fifth(), 0x1p-8);
    });
    return test::finish("lean nonlinearSys diff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

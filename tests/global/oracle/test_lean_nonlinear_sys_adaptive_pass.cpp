// test_lean_nonlinear_sys_adaptive_pass - one linearization of lin-adaptive against the oracle
//
// A pass at a fixed step size is CORALean's linReachAdaptivePassFloat bit for bit at nearest on
// the lean backend, at the tensor orders 2 and 3 (a square root, van der Pol with an input, the
// Robertson reaction), with the linear step of CORALean's reachFloatInput (coralean) and of the
// closed form (the default): the point of linearization, the matrix A, the sets (Rmax, the window,
// the end set), the error the loop accepts, the radius of its solution that the tuning reads
// (priv_error_radius_float, errorSolutionAdaptiveFloat) and the zero generators. The error over
// Rmax is the oracle's at both orders: at order 3 the quadratic map is CORA's of a zonotope
// (quadMapCora). The orders of its terms agree for every pattern of zero-width dimensions.
//
// Short horizon: the closed-form step runs on van der Pol only; the oracle needs 25 minutes for it
// on Robertson's three states (the code does not depend on the dimension).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       10-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSys/linReach_adaptive.m
// ORACLE: contDynamics/@nonlinearSys/private/priv_abstractionError_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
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

NonlinearSys robertson() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{-0.4 * x[0] + 100 * x[1] * x[2],
                                     0.4 * x[0] - 100 * x[1] * x[2] - 1000 * pow(x[1], 2),
                                     1000 * pow(x[1], 2)};
        },
        3, 1);
}

/// A square root: a Jacobian at a point is no point there, so the remainder has a slope term.
NonlinearSys square_root() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], sqrt(x[0]) + u[0]};
        },
        2, 1);
}

/// A system with its start set and input set.
struct Case {
    const char *name;
    NonlinearSys sys;
    Zonotope R, U;
    double dt;
};

std::vector<Case> cases() {
    // sqrt(3) and 3 / sqrt(3) round apart, so the slope term at x1 = 3 is not 0
    return {{"square root", square_root(),
             Zonotope(Tensor({3.0, 0.0}), Tensor({{0.03125, 0.0}, {0.0, 0.03125}})),
             Zonotope(Tensor({0.0}), Tensor({{0.015625}})), 1.0 / 1024},
            {"van der Pol", van_der_pol(),
             Zonotope(Tensor({1.4, 2.3}), Tensor({{0.05, 0.0}, {0.01, 0.05}, {0.002, 0.003}})),
             Zonotope(Tensor({0.0}), Tensor({{0.1}})), 0.02},
            {"Robertson", robertson(),
             Zonotope(Tensor({1.0, 0.0, 0.0}),
                      Tensor({{1e-3, 0.0, 0.0}, {0.0, 1e-4, 0.0}, {0.0, 0.0, 1e-4}})),
             Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})), 0.001}};
}

/// The passes without a result, as the oracle's: a step size beyond every Taylor order, and an
/// error of the window that overflows.
void aux_without_a_pass(const alg::LinearizationAdaptive &alg) {
    const NonlinearSys cube(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] * x[0] * x[0] + u[0]};
        },
        1, 1);
    const Zonotope U(Tensor({0.0}), Tensor({{0.1}}));
    const std::vector<Case> none{
        {"a long step", van_der_pol(),
         Zonotope(Tensor({1.4, 2.3}), Tensor({{0.05, 0.0}, {0.0, 0.05}})), U, 1e6},
        {"an overflow", cube, Zonotope(Tensor({0x1p300}), Tensor({{0x1p299}})), U, 0x1p-700}};
    for (const Case &c : none) {
        const std::vector<double> adm(std::size_t(c.sys.dim()), 0.0);
        const std::optional<Zonotope> in = c.U;
        // an overflowing range is raised, which the adaptive step takes as no pass
        std::optional<decltype(priv_lin_reach_adaptive_pass(c.sys, 2, in, alg, c.dt, c.R,
                                                            adm))::value_type>
            mine;
        try {
            mine = priv_lin_reach_adaptive_pass(c.sys, 2, in, alg, c.dt, c.R, adm);
        } catch (const Error &e) {
            test::check(e.id() == Error::reach_set_explosion, std::string(c.name) + ": the error");
        }
        const auto theirs = lean::NonlinearSys(c.sys).lin_reach_adaptive_pass(
            lean::Zonotope(c.U), lean::Zonotope(c.R), c.dt, 2,
            priv_column(c.R.center().expand_dims(-1), adm), alg);
        test::check(!mine && !theirs, std::string(c.name) + ": no pass on either side");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    for (const alg::LinearStep step : {alg::LinearStep::coralean, alg::LinearStep::closed_form}) {
        alg::LinearizationAdaptive alg;
        alg.linear_step = step;
        const bool closed = step == alg::LinearStep::closed_form;

        // the passes of both systems: the sets, then the error of the window over Rmax
        test::oracle::run("nonlinearSys.linReachAdaptivePass", [&](test::oracle::Random &) {
            for (Case &c : cases()) {
                // the oracle's closed form takes 25 minutes on Robertson (see the header)
                if (closed && c.sys.dim() > 2) {
                    continue;
                }
                const lean::NonlinearSys oracle(c.sys);
                const std::optional<Zonotope> U = c.U;
                const std::optional<lean::Zonotope> lean_input = lean::Zonotope(c.U);
                const std::vector<double> adm(std::size_t(c.sys.dim()), 0.0);
                for (const int kappa : {2, 3}) {
                    const std::string b = std::string(c.name) +
                                          (closed ? " closed form" : " coralean") + " at order " +
                                          std::to_string(kappa);
                    const std::optional<AdaptivePass> mine =
                        priv_lin_reach_adaptive_pass(c.sys, kappa, U, alg, c.dt, c.R, adm);
                    const auto theirs = oracle.lin_reach_adaptive_pass(
                        lean_input, lean::Zonotope(c.R), c.dt, kappa,
                        priv_column(c.R.center().expand_dims(-1), adm), alg);
                    test::check(mine.has_value() && theirs.has_value(), b + ": both converge");
                    if (!mine || !theirs) {
                        continue;
                    }
                    // the values and the sets of the pass
                    const Tensor &like = c.R.center().expand_dims(-1);
                    test::oracle::check(b + " xs", priv_column(like, mine->xs), theirs->xs);
                    test::oracle::check(b + " A", mine->A, theirs->A);
                    test::oracle::check(b + " Rmax", mine->Rmax, theirs->Rmax);
                    test::oracle::check(b + " time interval", mine->Rti, theirs->time_interval);
                    test::oracle::check(b + " time point", mine->Rtp, theirs->time_point);
                    test::oracle::check(b + " true error", priv_column(like, mine->true_error),
                                        theirs->true_error);
                    test::oracle::check(b + " abstrerr", priv_column(like, mine->abstrerr),
                                        theirs->abstrerr);
                    std::vector<bool> gzero(mine->gzero.begin(), mine->gzero.end());
                    test::check(gzero == theirs->g_zero, b + ": the zero generators");

                    // the error over Rmax from the point of the pass, against the oracle's
                    const Jacobians J =
                        c.sys.jacobian(priv_column(like, mine->xs).squeeze(-1), c.U.center());
                    const Zonotope V = priv_abstr_err_adaptive(c.sys, kappa, J.x, J.u, mine->xs,
                                                               mine->Rmax, U, alg.zeta_z);
                    const auto err = oracle.abstr_err_adaptive(lean_input, theirs->xs, theirs->Rmax,
                                                               kappa, alg.zeta_z);
                    test::oracle::check(b + " VerrorDyn", V, err.V);
                    test::oracle::check(b + " true error of V",
                                        priv_column(like, priv_norm_mag(priv_zonotope_box(V))),
                                        err.true_error);
                }
            }
        });
        test::oracle::run("nonlinearSys.linReachAdaptivePass",
                          [&](test::oracle::Random &) { aux_without_a_pass(alg); });
        // the orders of the error terms, for the dimensions of zero width and not
        test::oracle::run("nonlinearSys.ordersAdaptive", [&](test::oracle::Random &) {
            for (Case &c : cases()) {
                const lean::NonlinearSys oracle(c.sys);
                const int64_t n = c.sys.dim();
                const std::vector<double> adm(std::size_t(n), 0.0);
                const auto pass = priv_lin_reach_adaptive_pass(c.sys, 2, c.U, alg, c.dt, c.R, adm);
                if (!pass) {
                    continue;
                }
                const Tensor xs = priv_column(c.R.center().expand_dims(-1), pass->xs);
                // every pattern of zero-width dimensions
                for (int64_t mask = 0; mask < (int64_t(1) << n); ++mask) {
                    std::vector<bool> zero_width(static_cast<std::size_t>(n));
                    for (int64_t i = 0; i < n; ++i) {
                        zero_width[std::size_t(i)] = ((mask >> i) & 1) != 0;
                    }
                    const std::vector<char> flags(zero_width.begin(), zero_width.end());
                    // the orders from the Hessian enclosure at the point of the pass
                    const auto H =
                        c.sys.hessian_enclosure(Range(xs), Range(c.U.center().expand_dims(-1)));
                    const std::vector<int> mine = priv_adaptive_orders(
                        pass->A, flags, pass->gzero, H, n, c.sys.input_dim(), 100);
                    // the oracle's orders for the same pattern
                    const auto theirs = oracle.orders_adaptive(
                        lean::Zonotope(c.U), pass->A, xs, zero_width,
                        std::vector<bool>(pass->gzero.begin(), pass->gzero.end()));
                    bool same = mine.size() == theirs.size();
                    for (std::size_t i = 0; same && i < mine.size(); ++i) {
                        same = theirs[i] ? mine[i] == *theirs[i] : mine[i] < 0;
                    }
                    test::check(same, std::string(c.name) + ": the orders of the oracle");
                }
            }
        });
    }
    return test::finish("lean nonlinearSys adaptive pass");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

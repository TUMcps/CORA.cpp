// test_lean_nonlinear_sys_domain - nonlinear reach with tan and divisions against the oracle
//
// The steps of reach check that the dynamics are defined and smooth on every box their guarantee
// reads (CORALean's DynExpr.isRegularCheck). On dynamics with a division by a state, tan, log,
// sqrt, atan and a negative power the sets of linReach (region and loop), reach, linReach from a
// polynomial zonotope, the pass and the run of lin-adaptive are the oracle's bit for bit at
// nearest; where the start set holds a pole, or the run leaves the domain, the oracle refuses and
// so does CORA.cpp.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@contDynamics/linReach.m
// ORACLE: contDynamics/@contDynamics/reach.m
// ORACLE: contDynamics/@nonlinearSys/reach_adaptive.m
// ORACLE: coracpp/expr/enclose
// ORACLE: coracpp/nonlinearSys/derivative_rules

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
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
// The systems -------------------------------------------------------------------------------------

using Vars = std::vector<Expr>;

/// A division by a state and tan.
NonlinearSys tan_div() {
    return NonlinearSys(
        [](const Vars &x, const Vars &u) { return Vars{x[1] / x[0], tan(x[1]) + u[0]}; }, 2, 1);
}

/// log, atan, sqrt and a negative power.
NonlinearSys log_sqrt() {
    return NonlinearSys(
        [](const Vars &x, const Vars &u) {
            return Vars{log(x[0]) + atan(x[1]) + u[0], sqrt(x[0] + pow(x[1], 2)) - pow(x[0], -2)};
        },
        2, 1);
}

/// tan over a state-dependent divisor, one state.
NonlinearSys tan_over() {
    return NonlinearSys([](const Vars &x, const Vars &) { return Vars{tan(x[0]) / (2 + x[0])}; }, 1,
                        0);
}

/// x' = -1 / x: a run from near 0 runs into the pole.
NonlinearSys reciprocal() {
    return NonlinearSys([](const Vars &x, const Vars &) { return Vars{-(1 / x[0])}; }, 1, 0);
}

/// x' = tan(x), a start set that holds the pole at pi/2.
NonlinearSys tangent() {
    return NonlinearSys([](const Vars &x, const Vars &) { return Vars{tan(x[0])}; }, 1, 0);
}


// The sets and the algorithms ---------------------------------------------------------------------

Zonotope start() { return {Tensor({1.5, 0.5}), Tensor({{0x1p-6, 0.0}, {0.0, 0x1p-6}})}; }

Zonotope input() { return {Tensor({0.0}), Tensor({{0x1p-6}})}; }

Zonotope interval1(double c, double r) { return {Tensor({c}), Tensor::from_data({r}, {1, 1})}; }

alg::Linearization aux_alg(double dt, alg::LinearStep step, alg::ErrorBound bound) {
    alg::Linearization alg;
    alg.time_step = dt;
    alg.taylor_terms = 4;
    alg.zonotope_order = 50;
    alg.linear_step = step;
    alg.error_bound = bound;
    return alg;
}

std::optional<lean::Zonotope> aux_lean(const std::optional<Zonotope> &U) {
    return U ? std::optional<lean::Zonotope>(lean::Zonotope(*U)) : std::nullopt;
}


// The comparisons ---------------------------------------------------------------------------------

/// One step of both, the region and the loop: the sets bit for bit; a refusal in both.
void aux_step(const std::string &name, const NonlinearSys &sys, const Zonotope &R,
              const std::optional<Zonotope> &U, double dt) {
    for (const alg::ErrorBound bound : {alg::ErrorBound::region, alg::ErrorBound::loop}) {
        const bool loop = bound == alg::ErrorBound::loop;
        const std::string tag = name + (loop ? " loop" : " region");
        const alg::Linearization alg = aux_alg(dt, alg::LinearStep::coralean, bound);
        const std::optional<lean::LinReachResult> theirs = lean::NonlinearSys(sys).lin_reach(
            aux_lean(U), lean::Zonotope(R), alg, std::nullopt, loop);
        if (!theirs) {
            test::check(test::throws([&] { sys.init_reach(R, U, alg); }),
                        tag + ": the step fails as the oracle's does");
            continue;
        }
        const NonlinearStep mine = sys.init_reach(R, U, alg);
        oracle::check(tag + " time interval", mine.time_interval, theirs->time_interval);
        oracle::check(tag + " time point", mine.time_point, theirs->time_point);
        if (loop) {
            oracle::check(tag + " error", mine.error, *theirs->abstrerr);
        }
    }
}

/// A run of steps: the windows of the oracle's reach.
void aux_run(const std::string &name, const NonlinearSys &sys, const Zonotope &R,
             const std::optional<Zonotope> &U, double dt, int steps) {
    for (const alg::ErrorBound bound : {alg::ErrorBound::region, alg::ErrorBound::loop}) {
        const std::string tag = name + (bound == alg::ErrorBound::loop ? " loop" : " region");
        const alg::Linearization alg = aux_alg(dt, alg::LinearStep::coralean, bound);
        const auto theirs =
            lean::NonlinearSys(sys).reach(lean::Zonotope(R), aux_lean(U), dt * steps, alg);
        const ReachProblem<> problem{.initial_set = R, .input_set = U, .t_final = dt * steps};
        if (!theirs) {
            test::check(test::throws([&] { sys.reach(problem, alg); }),
                        tag + ": the run fails as the oracle's does");
            continue;
        }
        const ReachSet<> mine = sys.reach(problem, alg);
        test::check(mine.time_interval.size() == theirs->size(), tag + ": the number of steps");
        for (std::size_t k = 0; k < theirs->size() && k < mine.time_interval.size(); ++k) {
            // post reduces the sets of the later steps, which the oracle does not
            if (k == 0) {
                oracle::check(tag + " window", mine.time_interval[k], (*theirs)[k]);
            }
        }
    }
}

/// The polynomial zonotope step of alg lin.
void aux_poly(const std::string &name, const NonlinearSys &sys, const PolyZonotope &R,
              const std::optional<Zonotope> &U, double dt) {
    alg::Linearization alg = aux_alg(dt, alg::LinearStep::closed_form, alg::ErrorBound::loop);
    alg.zonotope_order = 100000;
    const auto theirs = lean::NonlinearSys(sys).lin_reach_poly(aux_lean(U), lean::PolyZonotope(R),
                                                               alg, std::nullopt, false);
    if (!theirs) {
        test::check(test::throws([&] { sys.init_reach(R, U, alg); }),
                    name + ": the step fails as the oracle's does");
        return;
    }
    const PolyNonlinearStep mine = sys.init_reach(R, U, alg);
    oracle::check(name + " time interval", mine.time_interval, theirs->time_interval);
    oracle::check(name + " time point", mine.time_point, theirs->time_point);
    oracle::check(name + " error", mine.error, theirs->abstrerr);
}

/// One pass of lin-adaptive at a fixed step size, orders 2 and 3.
void aux_pass(const std::string &name, const NonlinearSys &sys, const Zonotope &R,
              const std::optional<Zonotope> &U, double dt) {
    const alg::LinearizationAdaptive alg;
    const std::vector<double> adm(std::size_t(sys.dim()), 0.0);
    for (const int kappa : {2, 3}) {
        const std::string tag = name + " pass at order " + std::to_string(kappa);
        // the oracle's pass, then this one, which may leave the domain
        const Tensor like = R.center().expand_dims(-1);
        const auto theirs = lean::NonlinearSys(sys).lin_reach_adaptive_pass(
            aux_lean(U), lean::Zonotope(R), dt, kappa, priv_column(like, adm), alg);
        std::optional<AdaptivePass> mine;
        try {
            mine = priv_lin_reach_adaptive_pass(sys, kappa, U, alg, dt, R, adm);
        } catch (const Error &e) {
            test::check(e.id() == Error::out_of_domain, tag + ": the domain was left");
        }
        test::check(mine.has_value() == theirs.has_value(), tag + ": both or neither converge");
        if (!mine || !theirs) {
            continue;
        }
        oracle::check(tag + " time interval", mine->Rti, theirs->time_interval);
        oracle::check(tag + " time point", mine->Rtp, theirs->time_point);
        oracle::check(tag + " Rmax", mine->Rmax, theirs->Rmax);
        oracle::check(tag + " true error", priv_column(like, mine->true_error), theirs->true_error);
    }
}

/// The first steps of reach with lin-adaptive.
void aux_adaptive(const std::string &name, const NonlinearSys &sys, const Zonotope &R,
                  const std::optional<Zonotope> &U, double t_final, int steps) {
    const alg::LinearizationAdaptive alg;
    const lean::AdaptiveRun theirs =
        lean::NonlinearSys(sys).reach_adaptive(lean::Zonotope(R), aux_lean(U), t_final, alg, steps);
    const ReachSet<> mine = sys.reach({.initial_set = R, .input_set = U, .t_final = t_final}, alg);
    const auto K = std::size_t(steps);
    test::check(theirs.steps.size() == K && mine.time_interval.size() >= K,
                name + ": the same steps");
    if (theirs.steps.size() != K || mine.time_interval.size() < K) {
        return;
    }
    for (std::size_t k = 0; k < K; ++k) {
        oracle::check(name + " adaptive window " + std::to_string(k), mine.time_interval[k],
                      theirs.time_interval[k]);
    }
}

/// lin-adaptive halves its steps at the pole of -1 / x: reach fails, at the time where the oracle's
/// run ends before the horizon.
void aux_into_pole() {
    const Zonotope R = interval1(0x1p-4, 0x1p-5);
    const lean::AdaptiveRun theirs =
        lean::NonlinearSys(reciprocal())
            .reach_adaptive(lean::Zonotope(R), std::nullopt, 0.25, alg::LinearizationAdaptive{});
    std::string message;
    try {
        reciprocal().reach({.initial_set = R, .input_set = std::nullopt, .t_final = 0.25},
                           alg::LinearizationAdaptive{});
    } catch (const Error &e) {
        message = e.id() == Error::reach_set_explosion ? e.what() : "";
    }
    test::check(theirs.t < 0.25 &&
                    message.find("at the time " + std::to_string(theirs.t)) != std::string::npos,
                "a run into the pole fails at the oracle's step");
}

/// The box [lo, hi] of the one state is refused.
void aux_refused_box(const std::string &name, const NonlinearSys &sys, double lo, double hi) {
    const tensor::Range x(Tensor::from_data({lo}, {1, 1}), Tensor::from_data({hi}, {1, 1}));
    test::check(
        test::raises([&] { priv_check_domain(sys, x, std::nullopt); }, Error::out_of_domain),
        name + ": refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the ends at which a derivative's divisor underflows, and at which a logarithm is not defined
    aux_refused_box(
        "x^-4 next to 0",
        NonlinearSys([](const Vars &x, const Vars &) { return Vars{pow(x[0], -4)}; }, 1, 0), 1e-100,
        2e-100);
    aux_refused_box("log from 0",
                    NonlinearSys([](const Vars &x, const Vars &) { return Vars{log(x[0])}; }, 1, 0),
                    0.0, 1.0);
    oracle::run("nonlinearSys.linReach", [&](oracle::Random &) {
        aux_step("tan and a division", tan_div(), start(), input(), 0x1p-7);
        aux_step("log, atan, sqrt and x^-2", log_sqrt(), start(), input(), 0x1p-6);
        aux_step("tan over 2 + x", tan_over(), interval1(0.5, 0x1p-5), std::nullopt, 0x1p-6);
        // refusals: the pole of tan in the start set, a run into the pole of -1 / x
        aux_step("tan at its pole", tangent(), interval1(1.5, 0.125), std::nullopt, 0x1p-8);
        aux_step("-1/x, large step", reciprocal(), interval1(0x1p-4, 0x1p-5), std::nullopt, 0x1p-7);
        aux_step("-1/x, small step", reciprocal(), interval1(0x1p-4, 0x1p-5), std::nullopt, 0x1p-9);
    });
    // the runs, the polynomial steps and the adaptive algorithm
    oracle::run("nonlinearSys.reach", [&](oracle::Random &) {
        aux_run("tan and a division", tan_div(), start(), input(), 0x1p-7, 2);
        aux_run("-1/x leaves the domain", reciprocal(), interval1(0x1p-3, 0x1p-6), std::nullopt,
                0x1p-9, 8);
    });
    oracle::run("nonlinearSys.linReachPoly", [&](oracle::Random &) {
        const PolyZonotope R = PolyZonotope(start());
        aux_poly("log, atan, sqrt and x^-2", log_sqrt(), R, input(), 0x1p-6);
        aux_poly("tan and a division", tan_div(), R, input(), 0x1p-7);
    });
    oracle::run("nonlinearSys.linReachAdaptivePass", [&](oracle::Random &) {
        aux_pass("tan over 2 + x", tan_over(), interval1(0.5, 0x1p-5), std::nullopt, 0x1p-6);
        aux_pass("log, atan, sqrt and x^-2", log_sqrt(), start(), input(), 0x1p-8);
        aux_pass("tan at its pole", tangent(), interval1(1.5, 0.125), std::nullopt, 0x1p-8);
    });
    oracle::run("nonlinearSys.reachAdaptive", [&](oracle::Random &) {
        aux_adaptive("tan over 2 + x", tan_over(), interval1(0.5, 0x1p-5), std::nullopt, 0.25, 3);
        aux_into_pole();
    });
    return test::finish("lean nonlinearSys domain");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

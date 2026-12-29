// test_dynamics_falsify - falsify of discrete-time linear and of nonlinear systems
//
// Violations of unsafe and safe sets are found and confirmed by a simulation of the test (steps of
// its own); bounds that no run reaches are not falsified; for a linear system the least robustness
// is at most that of 500 random runs (fixed seed); wrong input is refused.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/falsify.m
// PROPERTY: contDynamics/@linearSysDT/falsify.m
// CORA: contDynamics/@nonlinearSys/falsify.m
// PROPERTY: contDynamics/@nonlinearSys/falsify.m
// CORA: contDynamics/@nonlinearSysDT/falsify.m
// CORA: hybridDynamics/@hybridAutomaton/falsify.m
// PROPERTY: hybridDynamics/@hybridAutomaton/falsify.m
// PROPERTY: contDynamics/@nonlinearSysDT/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using namespace cora::tensor;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The unsafe set x_0 >= bound, x_1 free.
Specification above(double bound) {
    return Specification::unsafe_set(Interval(vec({bound, -100.0}), vec({100.0, 100.0})));
}

/// The linear system of the tests.
LinearSysDT aux_linear() {
    return {Tensor({{1.0, 0.1}, {-0.1, 0.9}}),
            Tensor({{0.0}, {0.1}}),
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            0.1};
}

/// The problem of 20 steps from a box around (1, 0), inputs in [-1, 1].
FalsifyProblem aux_problem() {
    FalsifyProblem p;
    p.initial_set = Interval(vec({0.9, -0.1}), vec({1.1, 0.1})).zonotope();
    p.input_set = Interval(vec({-1.0}), vec({1.0})).zonotope();
    p.t_final = 2.0;
    return p;
}

/// The largest first state of the run by steps of next(x, u).
template <class Next>
double aux_peak(const FalsifyResult &r, const Next &next) {
    Tensor x = r.run.x0;
    double peak = x.slice(0, 0, 1).item();
    for (int64_t k = 0; k < r.run.u.shape()[0]; ++k) {
        x = next(x, r.run.u.slice(0, k, k + 1).reshape(Shape{1}));
        peak = std::max(peak, x.slice(0, 0, 1).item());
    }
    return peak;
}


// The properties ----------------------------------------------------------------------------------

/// A violation is found and confirmed; an unreachable one is not; the optimum beats random runs.
void linear() {
    const LinearSysDT sys = aux_linear();
    const auto next = [&](const Tensor &x, const Tensor &u) {
        return (sys.A().matmul(x.reshape(Shape{2, 1})) + sys.B()->matmul(u.reshape(Shape{1, 1})))
            .reshape(Shape{2});
    };
    // the peak of 500 random runs with constant pieces
    Rng rng(3);
    double sampled = -std::numeric_limits<double>::infinity();
    const Tensor X = aux_problem().initial_set->get().center();
    for (int run = 0; run < 500; ++run) {
        Tensor x = aux_problem().initial_set->get().rand_point(1, rng).reshape(Shape{2});
        Tensor u = X.zeros_like(Shape{1});
        for (int k = 0; k < 20; ++k) {
            if (k % 4 == 0) {
                u = Tensor::like(u, rng.uniform(1, -1.0, 1.0), {1});
            }
            x = next(x, u);
            sampled = std::max(sampled, x.slice(0, 0, 1).item());
        }
    }
    const FalsifyResult hit = falsify(sys, aux_problem(), {above(sampled - 0.01)});
    check(hit.falsified && hit.robustness < 0, "linear: a bound below a sampled run is falsified");
    check(aux_peak(hit, next) >= sampled - 0.01, "linear: the run violates it");
    const FalsifyResult far = falsify(sys, aux_problem(), {above(5.0)});
    check(!far.falsified && far.robustness > 0, "linear: an unreachable bound is not falsified");
    check(5.0 - far.robustness >= sampled - 1e-9, "linear: the optimum is at least every run");
    // a safe set that the runs leave
    const Specification safe =
        Specification::safe_set(Interval(vec({-10.0, -10.0}), vec({0.95, 10.0})));
    check(falsify(sys, aux_problem(), {safe}).falsified, "linear: a safe set");
}

/// The same for a nonlinear map and a nonlinear flow.
void nonlinear() {
    const auto f = [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        return std::vector<Expr>{x[0] + 0.1 * x[1], x[1] - 0.1 * sin(x[0]) + 0.1 * u[0]};
    };
    const NonlinearSysDT map(f, 2, 1, 0.1);
    const FalsifyResult hit = falsify(map, aux_problem(), {above(1.2)});
    const auto next = [&](const Tensor &x, const Tensor &u) { return map.next_state(x, u); };
    check(hit.falsified && aux_peak(hit, next) >= 1.2, "discrete: a violation, confirmed");
    check(!falsify(map, aux_problem(), {above(6.0)}).falsified, "discrete: unreachable");

    const NonlinearSys flow(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], -sin(x[0]) + u[0]};
        },
        2, 1);
    FalsifyOptions options;
    options.time_step = 0.1;
    const FalsifyResult found = falsify(flow, aux_problem(), {above(1.2)}, options);
    check(found.falsified, "continuous: a violation");
    // a finer integration of the test confirms it
    const auto fine = [&](const Tensor &x, const Tensor &u) {
        Tensor y = x;
        for (int i = 0; i < 100; ++i) {
            y = y + flow.dynamics(y, u) * 0.001;
        }
        return y;
    };
    check(aux_peak(found, fine) >= 1.19, "continuous: the run violates it");
}

/// multi_opt and the random algorithms find a violation and none that does not exist.
void algorithms() {
    const LinearSysDT sys = aux_linear();
    const LinearSys flow(Tensor({{0.0, 1.0}, {-1.0, 0.0}}), Tensor({{0.0}, {1.0}}));
    const FalsifyOptions single;
    FalsifyOptions multi;
    multi.algorithm = "multi_opt";
    // multi_opt attains the optimum of single_opt: both minimize over the same programs
    for (const double bound : {1.3, 5.0}) {
        const FalsifyResult a = falsify(sys, aux_problem(), {above(bound)}, single);
        const FalsifyResult b = falsify(sys, aux_problem(), {above(bound)}, multi);
        check(a.falsified == b.falsified, "multi_opt: the verdict of single_opt");
        const FalsifyResult c = falsify(flow, aux_problem(), {above(bound)}, multi);
        check(c.falsified == falsify(flow, aux_problem(), {above(bound)}).falsified,
              "multi_opt: a linear system");
    }
    FalsifyOptions few = multi;
    few.n_const_inp = 4;
    check(falsify(sys, aux_problem(), {above(1.2)}, few).n_const_inp == 4, "multi_opt: one grid");
    const NonlinearSysDT map(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] + 0.1 * x[1], x[1] - 0.1 * sin(x[0]) + 0.1 * u[0]};
        },
        2, 1, 0.1);
    check(falsify(map, aux_problem(), {above(1.2)}, multi).falsified, "multi_opt: nonlinear");

    // the random algorithms: a bound that they reach, and one that no run reaches
    for (const char *name : {"monte_carlo", "koopman"}) {
        FalsifyOptions o;
        o.algorithm = name;
        o.max_time = 20;
        const FalsifyResult hit = falsify(sys, aux_problem(), {above(1.11)}, o);
        check(hit.falsified && hit.robustness < 0, std::string(name) + ": a violation");
        const auto next = [&](const Tensor &x, const Tensor &u) {
            return (sys.A().matmul(x.reshape(Shape{2, 1})) +
                    sys.B()->matmul(u.reshape(Shape{1, 1})))
                .reshape(Shape{2});
        };
        check(aux_peak(hit, next) >= 1.11, std::string(name) + ": the run violates it");
        check(falsify(flow, aux_problem(), {above(1.11)}, o).falsified,
              std::string(name) + ": a linear system");
        o.max_time = 0.2;
        const FalsifyResult far = falsify(sys, aux_problem(), {above(9.0)}, o);
        check(!far.falsified && far.robustness > 0, std::string(name) + ": unreachable");
    }
}

/// A temporal-logic formula and a black box.
void formulas() {
    const LinearSysDT sys = aux_linear();
    FalsifyOptions o;
    o.algorithm = "monte_carlo";
    o.max_time = 20;
    const Specification low = Specification::logic(
        (StlExpr::variables("x", 2)[0] < 1.11).globally(StlInterval(0.0, 2.0)));
    const FalsifyResult hit = falsify(sys, aux_problem(), {low}, o);
    check(hit.falsified, "formula: globally below 1.11 is falsified");
    // the programs encode a formula on the grid; a surrogate does too
    for (const char *name : {"single_opt", "multi_opt", "koopman"}) {
        o.algorithm = name;
        o.n_const_inp = 10;
        check(falsify(sys, aux_problem(), {low}, o).falsified,
              std::string(name) + ": a formula is falsified");
        check(falsify(sys, aux_problem(), {low, above(9.0)}, o).falsified,
              std::string(name) + ": a formula beside a set");
    }
    o.n_const_inp = std::nullopt;
    // the black box: the system behind a function
    const FalsifySimulation sim = [&](const Tensor &x0, const Tensor &u) {
        std::vector<double> x, t;
        Tensor y = x0;
        const int64_t P = u.shape()[0];
        for (int64_t k = 0; k <= 20; ++k) {
            const std::vector<double> d = y.data();
            x.insert(x.end(), d.begin(), d.end());
            t.push_back(0.1 * double(k));
            if (k < 20) {
                const Tensor uk = u.slice(0, k * P / 20, k * P / 20 + 1);
                y = (sys.A().matmul(y.reshape(Shape{2, 1})) + sys.B()->matmul(uk))
                        .reshape(Shape{2});
            }
        }
        return Trajectory(std::nullopt, Tensor::like(x0, x, {21, 2}), std::nullopt, t);
    };
    // both random algorithms take the black box
    for (const char *name : {"monte_carlo", "koopman"}) {
        o.algorithm = name;
        check(falsify(sim, aux_problem(), {above(1.11)}, o).falsified,
              std::string(name) + ": a black box");
    }
    check(falsify(sim, aux_problem(), {low}, o).falsified, "koopman: a formula on a black box");
    o.algorithm = "single_opt";
    check(test::raises([&] { (void)falsify(sim, aux_problem(), {above(1.0)}, o); },
                       Error::not_supported),
          "a black box has no equations");
}

/// A ball that drops from [1, 1.2] with a push u and bounces with the restitution 0.75.
HybridAutomaton aux_ball() {
    const Polytope floor(Tensor({{-1.0, 0.0}}), vec({0.0}));
    const Polytope guard(Tensor({{0.0, 1.0}}), vec({0.0}), Tensor({{1.0, 0.0}}), vec({0.0}));
    const LinearReset bounce(Tensor({{1.0, 0.0}, {0.0, -0.75}}));
    const Tensor A({{0.0, 1.0}, {0.0, 0.0}});
    const Location fall("fall", floor, {Transition(guard, bounce, 0)},
                        LinearSys(A, Tensor({{0.0}, {1.0}})), vec({0.0, -9.81}));
    return HybridAutomaton("ball", {fall});
}

/// Every algorithm finds a height that the ball reaches after a bounce, none an unreachable one.
void hybrid() {
    const HybridAutomaton ball = aux_ball();
    FalsifyProblem p;
    p.initial_set = Interval(vec({1.0, 0.0}), vec({1.2, 0.0})).zonotope();
    p.input_set = Interval(vec({-1.0}), vec({1.0})).zonotope();
    p.t_final = 1.5;
    const auto high = [](double h) {
        return Specification::unsafe_set(Interval(vec({h, -100.0}), vec({100.0, 100.0})))
            .with_time(0.7, 1.5);
    };
    for (const char *name : {"single_opt", "multi_opt", "monte_carlo", "koopman"}) {
        FalsifyOptions o;
        o.algorithm = name;
        o.max_time = 10;
        const FalsifyResult hit = falsify(ball, p, {high(0.55)}, o);
        check(hit.falsified && hit.robustness < 0, std::string(name) + ": the bounce");
        o.max_time = 0.5;
        check(!falsify(ball, p, {high(3.0)}, o).falsified, std::string(name) + ": unreachable");
    }
    // the mixed-integer encoding: the solver starts where a bounce falls on a step
    FalsifyProblem up = p;
    up.initial_set = Interval(vec({0.9, -0.5}), vec({1.1, 0.5})).zonotope();
    up.input_set = std::nullopt;
    up.t_final = 1.0;
    const Specification after =
        Specification::unsafe_set(Interval(vec({-1.0, 1.5}), vec({0.5, 10.0})));
    FalsifyOptions mixed;
    mixed.dynamics = "mix_int";
    mixed.max_time = 120;
    const FalsifyResult hit = falsify(ball, up, {after}, mixed);
    check(hit.falsified && hit.robustness < 0, "mix_int: fast and upward after the bounce");
    mixed.dynamics = "other";
    check(test::raises([&] { (void)falsify(ball, up, {after}, mixed); }, Error::not_supported),
          "no such dynamics");
    // random heights: below the bounce a run is found, above the start none
    Rng rng(9);
    for (int t = 0; t < 4; ++t) {
        FalsifyOptions o;
        o.max_time = 10;
        const double low = rng.uniform(0.2, 0.5), above = rng.uniform(1.3, 3.0);
        const FalsifyResult found = falsify(ball, p, {high(low)}, o);
        check(found.falsified && found.robustness < 0, "random: a height after the bounce");
        o.max_time = 0.5;
        check(!falsify(ball, p, {high(above)}, o).falsified, "random: above the start");
    }
    check(test::raises([&] { (void)falsify(ball, p, {high(1.0)}, {}, 3); }, Error::wrong_value),
          "no such location");
}

/// Wrong input is refused.
void refusals() {
    const LinearSysDT sys = aux_linear();
    {
        ChecksScope off(false);
        check(!falsify(sys, aux_problem(), {above(5.0)}).falsified, "the checks off");
    }
    const auto raises = [&](const FalsifyProblem &p, const FalsifyOptions &o, Error::Id id) {
        return test::raises([&] { (void)falsify(sys, p, {above(1.0)}, o); }, id);
    };
    FalsifyOptions unknown;
    unknown.algorithm = "bisection";
    check(raises(aux_problem(), unknown, Error::wrong_value), "an unknown algorithm");
    FalsifyOptions step;
    step.time_step = 0.1;
    check(raises(aux_problem(), step, Error::not_supported), "time_step of a discrete system");
    FalsifyProblem p = aux_problem();
    p.t_final = 2.05;
    check(raises(p, {}, Error::wrong_value), "a horizon that is no multiple of the step");
    p = aux_problem();
    p.initial_set = std::nullopt;
    check(raises(p, {}, Error::wrong_value), "no initial set");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    linear();
    nonlinear();
    algorithms();
    formulas();
    hybrid();
    refusals();
    // while results are checked the violations are proved, and the verdicts are the same
    const LinProgCheckScope checked("on");
    linear();
    nonlinear();
    algorithms();
    formulas();
    return test::finish("sampled falsify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

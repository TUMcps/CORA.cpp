// test_nonlin_param_sys_reach - the reachable sets by every algorithm
//
//   STATED PROPERTY  the exact states of x' = p x^2 lie in the sets of every algorithm, for
//              constant and varying parameters
//   HAND       the runs that leave a set which treats f as affine in p (x' = p^2) or takes one
//              common parameter for a whole matrix of remainders (x1' = x1^2, x2' = -x1^2)
//   HAND       "linearization" gives the sets of the lifted NonlinearSys, value for value
//   HAND       one parameter set per step
//   ERROR      no parameter set, one per step for an algorithm that does not take it, a problem
//              with a noise set

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "param_systems.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::Rng;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kEnd = 0.4, kTol = 1e-9;

/// x' = p x^2 from x at time t.
double aux_quadratic(double p, double x, double t) { return x / (1 - p * x * t); }

/// The reachable set of x' = p x^2 by the algorithm holds the exact states, and how wide it ends.
template <class Alg>
double aux_holds(const std::string &name, const NonlinParamSys &sys, const Alg &alg) {
    const Zonotope X0(vec({1.0}), Tensor({{0.1}}));
    const Interval P(vec({0.5}), vec({1.0}));
    const ReachSet<> R = sys.reach({.initial_set = X0, .t_final = kEnd, .parameter_set = P}, alg);
    Rng rng(4);
    for (int k = 0; k < 60; ++k) {
        const std::vector<double> r = rng.uniform(3, 0.0, 1.0);
        const double p = 0.5 + 0.5 * r[0], x = 0.9 + 0.2 * r[1];
        const auto step = std::size_t(r[2] * double(R.time_interval.size()));
        const double t0 = R.time.empty() ? double(step) * R.time_step : R.time[step];
        const double t1 = R.time.empty() ? t0 + R.time_step : R.time[step + 1];
        check(R.time_interval[step].contains(vec({aux_quadratic(p, x, (t0 + t1) / 2)}), "exact",
                                             kTol) &&
                  R.time_point[step + 1].contains(vec({aux_quadratic(p, x, t1)}), "exact", kTol),
              name + ": an exact state is inside");
    }
    return R.time_point.back().interval().ball_radius().item();
}

/// The options of the linearization over the parameters.
alg::ParamLinearization aux_options(bool linear_remainder = false) {
    return {.time_step = 0.02, .taylor_terms = 4, .linear_remainder = linear_remainder};
}

/// The sets of every algorithm for one kind of parameters hold the exact states and end narrow: the
/// exact set at the end has the radius 0.3.
void aux_all_algorithms(ParamType type, const std::string &name) {
    const NonlinParamSys sys = test::quadratic(type);
    const alg::Linearization linear{.time_step = 0.02, .taylor_terms = 4};
    check(aux_holds(name + " linearization", sys, linear) < 0.7,
          name + ": linearization is narrow");
    check(aux_holds(name + " param_linearization", sys, aux_options()) < 0.7,
          name + ": param_linearization is narrow");
    check(aux_holds(name + " linear_remainder", sys, aux_options(true)) < 0.7,
          name + ": linear_remainder is narrow");
    check(aux_holds(name + " linearization_adaptive", sys, alg::LinearizationAdaptive{}) < 0.7,
          name + ": linearization_adaptive is narrow");
}

/// x' = p^2 with p in [1, 2]: the end is in [0.1, 0.4], so the set must reach 0.4.
void aux_not_affine() {
    const NonlinParamSys sys([](const test::Exprs &, const test::Exprs &,
                                const test::Exprs &p) { return test::Exprs{p[0] * p[0]}; },
                             1, 0, 1);
    const ReachProblem<> problem{.initial_set = Zonotope(vec({0.0}), Tensor({{0.001}})),
                                 .t_final = 0.1,
                                 .parameter_set = Interval(vec({1.0}), vec({2.0}))};
    const Interval end =
        sys.reach(problem, alg::ParamLinearization{.time_step = 0.1}).time_point.back().interval();
    check(end.sup().item() >= 0.401 - kTol && end.inf().item() <= 0.099 + kTol,
          "a system that is not affine in p: every p is covered");
}

/// x1' = x1^2, x2' = -x1^2 from x1 = 1: the end (1/0.9, 1 - 1/0.9) is in the set.
void aux_independent_remainders(bool linear_remainder) {
    const NonlinParamSys sys(
        [](const test::Exprs &x, const test::Exprs &, const test::Exprs &p) {
            return test::Exprs{x[0] * x[0] + p[0] * 0.0, -x[0] * x[0]};
        },
        2, 0, 1);
    const ReachProblem<> problem{.initial_set = Zonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}})),
                                 .t_final = 0.1,
                                 .parameter_set = Interval(vec({0.0}), vec({1.0}))};
    const Zonotope end =
        sys.reach(problem,
                  alg::ParamLinearization{.time_step = 0.1, .linear_remainder = linear_remainder})
            .time_point.back();
    check(end.contains(vec({1 / 0.9, 1 - 1 / 0.9}), "exact", kTol) &&
              end.contains(vec({-1 / 1.1, 1 / 1.1 - 1}), "exact", kTol),
          "the remainders of the entries are independent");
}

/// x' = p (x + 1) from 0 with p in [-1, 1]: the ends e^(p h) - 1, whose second order holds the
/// product of the parameter of the matrix and that of the constant term.
void aux_tied_input() {
    const NonlinParamSys sys([](const test::Exprs &x, const test::Exprs &,
                                const test::Exprs &p) { return test::Exprs{p[0] * (x[0] + 1.0)}; },
                             1, 0, 1);
    for (const double h : {0.5, 1.0}) {
        const Zonotope end =
            sys.reach({.initial_set = Zonotope(vec({0.0}), Tensor::zeros({0, 1})),
                       .t_final = h,
                       .parameter_set = Interval(vec({-1.0}), vec({1.0}))},
                      alg::ParamLinearization{
                          .time_step = h, .taylor_terms = 8, .intermediate_terms = 4})
                .time_point.back();
        check(end.contains(vec({std::exp(h) - 1}), "exact", kTol) &&
                  end.contains(vec({std::exp(-h) - 1}), "exact", kTol),
              "the constant term shares the parameter of the matrix");
    }
}

/// "linearization" is that of NonlinearSys on (x, p), projected to x.
void aux_lifted() {
    const alg::Linearization linear{.time_step = 0.02, .taylor_terms = 4};
    const Zonotope X0(vec({1.0}), Tensor({{0.1}}));
    const Interval P(vec({0.5}), vec({1.0}));
    const ReachSet<> R =
        test::quadratic().reach({.initial_set = X0, .t_final = kEnd, .parameter_set = P}, linear);
    const ReachSet<> S = test::quadratic().nonlinear_sys().reach(
        {.initial_set = X0.cart_prod(P.zonotope()), .t_final = kEnd}, linear);
    const Zonotope &a = R.time_point.back(), &b = S.time_point.back();
    check(a.center().item() == b.center().slice(0, 0, 1).item() &&
              a.generators().data() == b.generators().slice(1, 0, 1).data() && R.proven == S.proven,
          "the sets of the lifted system, value for value");
    // parameters as numbers: the system at them
    const Interval p1(vec({1.0}), vec({1.0}));
    const ReachSet<> N =
        test::quadratic().reach({.initial_set = X0, .t_final = kEnd, .parameter_set = p1}, linear);
    const ReachSet<> M =
        test::quadratic().at(vec({1.0})).reach({.initial_set = X0, .t_final = kEnd}, linear);
    check(N.time_point.back().generators().data() == M.time_point.back().generators().data(),
          "a parameter as a number");
}

/// x' = p with p = 1 in the first half and p = -1 in the second ends where it started.
void aux_per_step() {
    const NonlinParamSys sys([](const test::Exprs &, const test::Exprs &,
                                const test::Exprs &p) { return test::Exprs{p[0]}; },
                             1, 0, 1, ParamType::varying);
    const Tensor rows({{1.0}, {-1.0}});
    ReachProblem<> problem{.initial_set = Zonotope(vec({0.0}), Tensor({{0.1}})),
                           .t_final = 0.2,
                           .parameter_set = Interval(rows, rows)};
    // p = 1 for the first step, p = -1 for the second
    const alg::ParamLinearization alg{.time_step = 0.1};
    const ReachSet<> R = sys.reach(problem, alg);
    check(close(R.time_point[1].center(), {0.1}) && close(R.time_point[2].center(), {0.0}) &&
              close(R.time_point[2].interval().sup(), {0.1}),
          "one parameter set per step");
    // errors
    check(test::raises([&] { sys.reach(problem, alg::Linearization{.time_step = 0.1}); },
                       Error::not_supported),
          "refused: one per step with linearization");
    problem.parameter_set = std::nullopt;
    check(test::raises([&] { sys.reach(problem, alg); }, Error::wrong_value),
          "refused: no parameter set");
    problem.parameter_set = Interval(vec({1.0}), vec({1.0}));
    problem.noise_set = problem.initial_set;
    check(test::raises([&] { sys.reach(problem, alg); }, Error::not_supported),
          "refused: a noise set");
}

/// x' = -p x + u with inputs: the closed form, by every algorithm of fixed steps.
template <class Alg>
void aux_inputs(const std::string &name, const Alg &alg) {
    const Zonotope X0(vec({1.0}), Tensor({{0.1}})), U(vec({0.5}), Tensor({{0.2}}));
    const Interval P(vec({1.0}), vec({2.0}));
    const ReachSet<> R = test::decay().reach(
        {.initial_set = X0, .input_set = U, .t_final = kEnd, .parameter_set = P}, alg);
    Rng rng(4);
    for (int k = 0; k < 40; ++k) {
        const std::vector<double> r = rng.uniform(3, 0.0, 1.0);
        const double p = 1 + r[0], x = 0.9 + 0.2 * r[1], u = 0.3 + 0.4 * r[2];
        const double end = std::exp(-p * kEnd) * x + (1 - std::exp(-p * kEnd)) * u / p;
        check(R.time_point.back().contains(vec({end}), "exact", kTol),
              name + ": an end under an input is inside");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_all_algorithms(ParamType::constant, "constant");
    aux_all_algorithms(ParamType::varying, "varying");
    // the runs that an unsound linearization misses
    aux_not_affine();
    aux_independent_remainders(false);
    aux_independent_remainders(true);
    aux_tied_input();
    aux_lifted();
    aux_per_step();
    // with inputs
    aux_inputs("linearization", alg::Linearization{.time_step = 0.02, .taylor_terms = 4});
    aux_inputs("param_linearization", aux_options());
    aux_inputs("linear_remainder", aux_options(true));
    // the algorithms by name
    const ReachProblem<> problem{.initial_set = Zonotope(vec({1.0}), Tensor({{0.1}})),
                                 .t_final = 0.1,
                                 .parameter_set = Interval(vec({0.5}), vec({1.0}))};
    const ReachSet<> R = test::quadratic().reach(problem, "param_linearization",
                                                 {{"time_step", 0.05}, {"taylor_terms", 5}});
    check(R.time_point.size() == 3, "by name");
    // the same without the checks
    ChecksScope off(false);
    check(test::quadratic()
                  .reach(problem, "param_linearization", {{"time_step", 0.05}})
                  .time_point.size() == 3,
          "valid with checks off");
    return test::finish("nonlin_param_sys reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

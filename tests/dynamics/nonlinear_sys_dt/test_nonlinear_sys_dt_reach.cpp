// test_nonlinear_sys_dt_reach - nonlinearSysDT reach, post and outputSet: hand cases and enclosures
//
// A linear system has no linearization error, so its sets are written out by hand; for a nonlinear
// system with a nonlinear output equation, the sampled trajectories of every tensor order lie in
// the sets. The pinned oracle serves no nonlinearSysDT operation (docs/oracle-requests.md), so
// there is no oracle comparison yet.

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/reach.m
// CORA: contDynamics/@nonlinearSysDT/post.m
// CORA: contDynamics/@nonlinearSysDT/linReach.m
// CORA: contDynamics/@nonlinearSysDT/nonlinearSysDT.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_linearize.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_linError_mixed_noInt.m
// CORA: contDynamics/@nonlinearSysDT/private/priv_linError_thirdOrder.m
// CORA: contDynamics/@contDynamics/outputSet.m
// PROPERTY: contDynamics/@nonlinearSysDT/reach.m
// PROPERTY: contDynamics/@nonlinearSysDT/linReach.m
// PROPERTY: contDynamics/@contDynamics/outputSet.m
// PROPERTY: contDynamics/@nonlinearSysDT/post.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_linearize.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_linError_mixed_noInt.m
// PROPERTY: contDynamics/@nonlinearSysDT/private/priv_linError_thirdOrder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x+ = (x0 + 0.1 x1 + u, x1 - 0.1 sin x0), the output y = x0 x1 + x0.
NonlinearSysDT aux_pendulum() {
    return NonlinearSysDT(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] + 0.1 * x[1] + u[0], x[1] - 0.1 * sin(x[0])};
        },
        2, 1, 0.1,
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{x[0] * x[1] + x[0]};
        },
        1);
}

Zonotope aux_start(double radius) {
    return Zonotope(test::vec({1.0, 0.5}), Tensor({{radius, 0.0}, {0.0, radius}}));
}

/// A number in [-1, 1].
double aux_uniform(Rng &rng) {
    double v = 0;
    rng.uniform(&v, 1, -1.0, 1.0);
    return v;
}

/// Whether the point (a vector) lies in the interval enclosure of Z.
bool aux_in_hull(const Zonotope &Z, const Tensor &p) {
    const Interval I = Z.interval();
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data(), v = p.data();
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (v[i] < lo[i] - 1e-12 || v[i] > hi[i] + 1e-12) {
            return false;
        }
    }
    return true;
}

/// x+ = 0.5 x + u from [0.8, 1.2] with u in [-0.1, 0.1]: [0.3, 0.7] after one step, exactly.
void a_linear_system_has_no_error(const std::string &b) {
    const NonlinearSysDT sys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.5 * x[0] + u[0]};
        },
        1, 1, 0.25);
    const Zonotope X0(test::vec({1.0}), Tensor({{0.2}})), U(test::vec({0.0}), Tensor({{0.1}}));
    const ReachProblem<> problem{.initial_set = X0, .input_set = U, .t_final = 0.5};
    const alg::DiscreteLinearization alg{.zonotope_order = 5};
    const ReachSet<> R = sys.reach(problem, alg);
    const ReachSet<> Y = sys.output_set(R, problem, alg);
    check(R.time_point.size() == 3 && Y.time_point.size() == 3 && R.time_step == 0.25,
          b + ": three time points");
    const Interval I1 = R.time_point[1].interval();
    check(test::close(I1.inf(), {0.3}, 1e-12) && test::close(I1.sup(), {0.7}, 1e-12),
          b + ": the first step");
    // the second step: 0.5 [0.3, 0.7] + [-0.1, 0.1] = [0.05, 0.45]
    const Interval I2 = R.time_point[2].interval();
    check(test::close(I2.inf(), {0.05}, 1e-12) && test::close(I2.sup(), {0.45}, 1e-12),
          b + ": the second step");
    // y = x: the outputs are the states, and there is no error
    check(test::close(Y.time_point[1].center(), R.time_point[1].center(), 0) &&
              test::close(R.error[1].interval().sup(), {0.0}, 1e-15),
          b + ": the output set is the state set, the error is 0");
}

/// Sampled trajectories lie in the states and the outputs, for each order of the two equations.
void trajectories_lie_in_the_sets(const std::string &b) {
    const NonlinearSysDT sys = aux_pendulum();
    const Zonotope X0 = aux_start(0.05), U(test::vec({0.0}), Tensor({{0.01}}));
    for (int order : {2, 3}) {
        for (int order_out : {2, 3}) {
            const ReachProblem<> problem{.initial_set = X0, .input_set = U, .t_final = 0.5};
            const alg::DiscreteLinearization alg{.tensor_order = order,
                                                 .tensor_order_output = order_out};
            const ReachSet<> R = sys.reach(problem, alg);
            const ReachSet<> Y = sys.output_set(R, problem, alg);
            Rng rng(7);
            bool inside = true;
            for (int s = 0; s < 40; ++s) {
                // a start point and a constant input
                Tensor x =
                    test::vec({1.0 + 0.05 * aux_uniform(rng), 0.5 + 0.05 * aux_uniform(rng)});
                const Tensor u = test::vec({0.01 * aux_uniform(rng)});
                for (std::size_t k = 0; k < R.time_point.size(); ++k) {
                    inside = inside && aux_in_hull(R.time_point[k], x) &&
                             aux_in_hull(Y.time_point[k], sys.output(x, u));
                    x = sys.next_state(x, u);
                }
            }
            check(inside, b + ": trajectories in the sets, orders " + std::to_string(order) + "/" +
                              std::to_string(order_out));
        }
    }
}

/// The sets of post and reach agree, and an output skipped gives the states.
void post_and_the_output_option(const std::string &b) {
    const NonlinearSysDT sys = aux_pendulum();
    const Zonotope X0 = aux_start(0.05), U(test::vec({0.0}), Tensor({{0.01}}));
    // the first set of reach after the start is the step of post
    const alg::DiscreteLinearization alg{};
    const ReachSet<> R = sys.reach({.initial_set = X0, .input_set = U, .t_final = 0.1}, alg);
    const auto [post_set, post_error] = sys.post(X0, U, alg);
    check(test::close(post_set.center(), R.time_point[1].center(), 0) &&
              test::close(post_set.generators(), R.time_point[1].generators(), 0),
          b + ": post is the first step of reach");
    const ReachProblem<> problem{.initial_set = X0, .input_set = U, .t_final = 0.1};
    const alg::DiscreteLinearization skipped{.compute_output_set = false};
    const ReachSet<> S = sys.reach(problem, skipped);
    check(test::close(sys.output_set(S, problem, skipped).time_point[1].center(),
                      S.time_point[1].center(), 0),
          b + ": no output set: the states");
    // the output equation has one component and is not linear
    check(sys.output_dim() == 1 && !sys.output_is_linear(), b + ": the output equation");
}

void wrong_arguments_are_described(const std::string &b) {
    const NonlinearSysDT sys = aux_pendulum();
    const Zonotope X0 = aux_start(0.05);
    check(test::raises([&] { sys.reach({.t_final = 0.1}, alg::DiscreteLinearization{}); },
                       Error::wrong_value),
          b + ": no initial set");
    check(test::raises(
              [&] {
                  // the system has no state at 0.25, its sampling time is 0.1
                  sys.reach({.initial_set = X0, .t_final = 0.25}, alg::DiscreteLinearization{});
              },
              Error::wrong_value),
          b + ": a horizon that is no multiple of the sampling time");
    check(test::raises(
              [&] {
                  // a start set of dimension 1 for a system of dimension 2
                  sys.reach(
                      {.initial_set = Zonotope(test::vec({1.0}), Tensor({{0.1}})), .t_final = 0.1},
                      alg::DiscreteLinearization{});
              },
              Error::not_supported),
          b + ": a set of the wrong dimension");
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = X0, .t_final = 0.1},
                            alg::DiscreteLinearization{.tensor_order = 4});
                  // a tensor order other than 2 and 3
              },
              Error::wrong_value),
          b + ": tensor_order 4");
    // a sampling time of 0
    check(test::raises(
              [&] {
                  NonlinearSysDT([](const std::vector<Expr> &x) { return std::vector<Expr>{x[0]}; },
                                 1, 0.0);
              },
              Error::wrong_input_in_constructor),
          b + ": a zero sampling time");
}

void checks_and_their_switch() {
    const NonlinearSysDT sys = aux_pendulum();
    const Zonotope X0 = aux_start(0.05);
    const ReachSet<> on =
        sys.reach({.initial_set = X0, .t_final = 0.2}, alg::DiscreteLinearization{});
    ChecksScope off(false);
    const ReachSet<> no =
        sys.reach({.initial_set = X0, .t_final = 0.2}, alg::DiscreteLinearization{});
    check(test::close(no.time_point.back().center(), on.time_point.back().center(), 0),
          "reach: the same with the checks off");
}

/// The set of one state around c with the radius r.
Zonotope aux_line(double c, double r) { return Zonotope(test::vec({c}), Tensor({{r}})); }

/// States that overflow, which reach returned with NaN or infinite entries: refused at the step
/// that overflows, of a zonotope and of a polynomial zonotope, for both tensor orders.
void states_that_overflow_are_refused(const std::string &b) {
    struct Case {
        std::string name;
        VectorField f;
        double start;
        int finite; ///< the last step with finite states
    };
    const std::vector<Case> cases{
        {"x+ = 1e200 x", [](const std::vector<Expr> &x) { return std::vector{1e200 * x[0]}; }, 1,
         1},
        {"x+ = x^2", [](const std::vector<Expr> &x) { return std::vector{x[0] * x[0]}; }, 10, 8},
        {"x+ = x^3", [](const std::vector<Expr> &x) { return std::vector{x[0] * x[0] * x[0]}; }, 10,
         5},
        {"x+ = exp x", [](const std::vector<Expr> &x) { return std::vector{exp(x[0])}; }, 1, 3},
    };
    for (const Case &c : cases) {
        const NonlinearSysDT sys(c.f, 1, 1.0);
        const Zonotope X0 = aux_line(c.start, 0.1);
        for (const int order : {2, 3}) {
            const alg::DiscreteLinearization a{.tensor_order = order};
            const std::string name = b + ": " + c.name + ", order " + std::to_string(order);
            const auto reach = [&](auto X, int steps) {
                return sys.reach(
                    ReachProblem<decltype(X)>{.initial_set = X, .t_final = 1.0 * steps}, a);
            };
            // the last finite step, then the first that overflows
            check(reach(X0, c.finite).time_point.size() == std::size_t(c.finite) + 1 &&
                      reach(PolyZonotope(X0), c.finite).completed,
                  name + ": the steps before");
            check(test::raises([&] { (void)reach(X0, c.finite + 1); }, Error::reach_set_explosion,
                               "lower t_final"),
                  name + ": a zonotope");
            check(test::raises([&] { (void)reach(PolyZonotope(X0), c.finite + 1); },
                               Error::reach_set_explosion, "lower t_final"),
                  name + ": a polynomial zonotope");
        }
    }
    // post and the reduction, whose sum of the generators overflows
    const NonlinearSysDT same([](const std::vector<Expr> &x) { return std::vector{1.0 * x[0]}; }, 1,
                              1.0);
    const Zonotope wide(test::vec({0.0}), Tensor({{1e308}, {1e308}}));
    check(test::raises(
              [&] {
                  (void)same.post(wide, std::nullopt,
                                  alg::DiscreteLinearization{.zonotope_order = 1});
              },
              Error::reach_set_explosion),
          b + ": post, a reduction that overflows");
}

/// Large states that stay finite are those of the hand computation, bit for bit.
void large_finite_states_are_kept(const std::string &b) {
    // x+ = 2^300 x, y = 2^100 x from [1 - 1/8, 1 + 1/8]: powers of 2, without rounding
    const double p300 = std::ldexp(1.0, 300), p100 = std::ldexp(1.0, 100);
    const NonlinearSysDT sys([&](const std::vector<Expr> &x,
                                 const std::vector<Expr> &) { return std::vector{p300 * x[0]}; },
                             1, 1, 1.0,
                             [&](const std::vector<Expr> &x, const std::vector<Expr> &) {
                                 return std::vector{p100 * x[0]};
                             },
                             1);
    const ReachProblem<> problem{.initial_set = aux_line(1, 0.125), .t_final = 3};
    const alg::DiscreteLinearization a{};
    const ReachSet<> R = sys.reach(problem, a), Y = sys.output_set(R, problem, a);
    for (int k = 0; k < 4; ++k) {
        const double x = std::ldexp(1.0, 300 * k);
        const auto at = std::size_t(k);
        check(test::close(R.time_point[at].interval().inf(), {0.875 * x}, 0) &&
                  test::close(R.time_point[at].interval().sup(), {1.125 * x}, 0) &&
                  test::close(Y.time_point[at].center(), {p100 * x}, 0),
              b + ": finite, step " + std::to_string(k));
    }
    // the output of a state of 2^960 overflows although the state is finite
    const Zonotope X = aux_line(std::ldexp(1.0, 960), 1.0);
    check(test::raises([&] { (void)sys.output_set(X, std::nullopt, a); },
                       Error::reach_set_explosion, "lower t_final") &&
              test::raises([&] { (void)sys.output_set(PolyZonotope(X), std::nullopt, a); },
                           Error::reach_set_explosion),
          b + ": an output that overflows");
}

/// Reach, output_set and simulate refuse what does not fit the system; each message names the
/// function the user called.
void refusals() {
    const NonlinearSysDT sys = aux_pendulum();
    const NonlinearSysDT free(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], -x[0]}; }, 2, 0.1);
    const Zonotope X0 = aux_start(0.05), U2(test::vec({0.0, 0.0}), Tensor::eye(2));
    const alg::DiscreteLinearization alg{};
    const double inf = std::numeric_limits<double>::infinity();
    const Tensor x0 = Tensor::zeros({1, 2});
    test::refuses_all({
        {"an input set without inputs",
         [&] { free.reach({.initial_set = X0, .input_set = U2, .t_final = 0.2}, alg); },
         Error::not_supported, "NonlinearSysDT.reach"},
        {"U of two inputs",
         [&] { sys.reach({.initial_set = X0, .input_set = U2, .t_final = 0.2}, alg); },
         Error::dimension_mismatch, "NonlinearSysDT.reach"},
        // an infinite horizon, and the cases below it
        {"an infinite horizon", [&] { sys.reach({.initial_set = X0, .t_final = inf}, alg); },
         Error::wrong_value, "NonlinearSysDT.reach"},
        {"output_set of no time points",
         [&] { sys.output_set(ReachSet<>{}, {.initial_set = X0, .t_final = 0.2}, alg); },
         Error::wrong_value, "NonlinearSysDT.output_set"},
        {"an input without inputs",
         [&] { free.simulate({.initial_state = x0, .input = Tensor::zeros({1}), .t_final = 0.2}); },
         Error::not_supported, "NonlinearSysDT.simulate"},
        {"input and input_signal",
         [&] {
             sys.simulate({.initial_state = x0,
                           .input = Tensor::zeros({1}),
                           .t_final = 0.2,
                           .input_signal = std::vector<Tensor>{Tensor::zeros({1, 1})}});
         },
         Error::wrong_value, "NonlinearSysDT.simulate"},
        // a horizon of zero, and the cases below it
        {"a horizon of zero", [&] { sys.simulate({.initial_state = x0, .t_final = 0.0}); },
         Error::wrong_value, "NonlinearSysDT.simulate"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        states_that_overflow_are_refused(b);
        large_finite_states_are_kept(b);
        a_linear_system_has_no_error(b);
        trajectories_lie_in_the_sets(b);
        post_and_the_output_option(b);
        wrong_arguments_are_described(b);
    });
    checks_and_their_switch();
    refusals();
    return test::finish("nonlinearSysDT reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

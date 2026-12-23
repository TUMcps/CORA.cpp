// test_nonlinear_sys_reach - nonlinearSys reach: exact on a linear system, and simulations of the
//
// van der Pol oscillator, also forced by an input, stay inside the enclosures

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/linReach.m
// CORA: contDynamics/@contDynamics/reach.m
// CORA: contDynamics/@nonlinearSys/nonlinearSys.m
// CORA: contDynamics/@nonlinearSys/initReach.m
// CORA: contDynamics/@nonlinearSys/post.m
// PROPERTY: contDynamics/@contDynamics/linReach.m
// PROPERTY: contDynamics/@nonlinearSys/initReach.m
// PROPERTY: contDynamics/@nonlinearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

NonlinearSys van_der_pol() {
    return NonlinearSys(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{x[1], (1 - x[0] * x[0]) * x[1] - x[0]};
        },
        2);
}

Zonotope van_der_pol_start() {
    return Zonotope(Tensor({1.4, 2.3}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
}

/// Whether the row j of the points (N, n) lies in the interval enclosure of Z, up to `tol`.
bool in_box(const Zonotope &Z, const std::vector<double> &points, int64_t j, double tol) {
    const Interval I = Z.interval();
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        const double v = points[std::size_t(j) * lo.size() + i];
        if (!(v >= lo[i] - tol && v <= hi[i] + tol)) {
            return false; // a NaN is outside
        }
    }
    return true;
}

/// x' = A x is what linear_sys solves: the time-point sets agree up to the Taylor series.
void a_linear_system_gives_the_linear_result(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{-0.1 * x[0] + x[1], -x[0] - 0.1 * x[1]};
        },
        2);
    const Zonotope X0(Tensor({1.0, 0.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    const ReachSet<> R = sys.reach({.initial_set = X0, .t_final = 1.0},
                                   alg::Linearization{.time_step = 0.05, .taylor_terms = 8});
    const ReachSet<> linear = LinearSys(Tensor({{-0.1, 1.0}, {-1.0, -0.1}}))
                                  .reach({.initial_set = X0, .t_final = 1.0},
                                         alg::Standard{.time_step = 0.05, .taylor_terms = 8});
    check(R.time_interval.size() == 20 && R.time_point.size() == 21, b + ": 20 steps");
    const std::vector<double> a = R.time_point.back().interval().sup().data();
    const std::vector<double> c = linear.time_point.back().interval().sup().data();
    check(std::abs(a[0] - c[0]) < 1e-6 && std::abs(a[1] - c[1]) < 1e-6,
          b + ": the last set is that of linear_sys");
}

/// Trajectories from random and from extreme points of the start set stay inside: at the time
/// points in the point sets, and at five times per step in the sets over the step.
void simulations_stay_in_the_enclosures(const std::string &b) {
    const double dt = 0.005;
    const NonlinearSys sys = van_der_pol();
    const Zonotope X0 = van_der_pol_start();
    const ReachSet<> R = sys.reach({.initial_set = X0, .t_final = 2.0},
                                   alg::Linearization{.time_step = dt, .taylor_terms = 4});
    check(R.time_point.size() == R.time_interval.size() + 1, b + ": a point set more than steps");

    cora::Rng rng(1);
    for (const std::string type : {"standard", "extreme"}) {
        const Tensor x0 = X0.rand_point(30, type, rng); // rows (N, n)
        const std::vector<Tensor> x = sys.simulate({.initial_state = x0, .t_final = 2.0},
                                                   alg::RungeKutta4{.time_step = dt / 5})
                                          .points();
        int outside = 0;
        for (std::size_t k = 0; k < x.size(); ++k) {
            const std::size_t step = std::min(k / 5, R.time_interval.size() - 1);
            const std::vector<double> d = x[k].data();
            for (int j = 0; j < 30; ++j) {
                outside += !in_box(R.time_interval[step], d, j, 1e-9);
                // every sampled trajectory stays in its enclosures
                if (k % 5 == 0) {
                    outside += !in_box(R.time_point[k / 5], d, j, 1e-9);
                }
            }
        }
        check(outside == 0,
              b + ": " + type + " points left the enclosure " + std::to_string(outside) + " times");
    }
}

/// The enclosures are usable: over a whole period of the oscillation the interval enclosure stays
/// small.
void the_enclosure_stays_tight(const std::string &b) {
    const ReachSet<> R =
        van_der_pol().reach({.initial_set = van_der_pol_start(), .t_final = 6.74},
                            alg::Linearization{.time_step = 0.005, .taylor_terms = 4});
    double widest = 0;
    for (const Zonotope &Z : R.time_interval) {
        const Interval box = Z.interval();
        const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
        widest = std::max({widest, hi[0] - lo[0], hi[1] - lo[1]});
    }
    check(widest < 2.5, b + ": the widest interval is " + std::to_string(widest));
}

void the_zonotope_order_limits_the_generators(const std::string &b) {
    const ReachSet<> R = van_der_pol().reach(
        {.initial_set = van_der_pol_start(), .t_final = 1.0},
        alg::Linearization{.time_step = 0.02, .taylor_terms = 4, .zonotope_order = 3});
    // CORA reduces in post, so the sets of the first step keep all their generators
    int64_t most = 0;
    for (std::size_t k = 2; k < R.time_point.size(); ++k) {
        most = std::max(most, R.time_point[k].nr_generators());
    }
    check(most <= 3 * 2, b + ": at most order * n = 6 generators, found " + std::to_string(most));
}

/// The forced van der Pol oscillator x0' = x1, x1' = (1 - x0^2) x1 - x0 + u, u in [-0.1, 0.1]:
/// trajectories with random constant inputs stay in the enclosures, at tensor orders 2 and 3 and
/// with each of the linear steps.
void forced_simulations_stay_in_the_enclosures(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1);
    const Zonotope X0 = van_der_pol_start(), U(Tensor({0.0}), Tensor({{0.1}}));
    for (const auto &[order, linear_step] :
         {std::pair{2, alg::LinearStep::closed_form}, std::pair{3, alg::LinearStep::closed_form},
          std::pair{2, alg::LinearStep::cora}, std::pair{2, alg::LinearStep::coralean}}) {
        const ReachSet<> R = sys.reach({.initial_set = X0, .input_set = U, .t_final = 1.0},
                                       alg::Linearization{.time_step = 0.01,
                                                          .taylor_terms = 4,
                                                          .zonotope_order = 20,
                                                          .tensor_order = order,
                                                          .error_order = 5,
                                                          .intermediate_order = 10,
                                                          .linear_step = linear_step});
        // random runs under constant inputs
        cora::Rng rng(7);
        const std::vector<Tensor> x =
            sys.simulate_random({.initial_set = Set(X0), .input_set = U, .t_final = 1.0},
                                alg::RungeKutta4{.time_step = 0.01}, 20, rng)
                .points();
        int outside = 0;
        // every sampled state lies in the interval enclosure of its time-point set
        for (std::size_t k = 0; k < x.size(); ++k) {
            const std::vector<double> d = x[k].data();
            for (int j = 0; j < 20; ++j) {
                outside += !in_box(R.time_point[k], d, j, 1e-9);
            }
        }
        check(outside == 0, b + ": tensor order " + std::to_string(order) + ", linear step " +
                                std::to_string(int(linear_step)) + ": " + std::to_string(outside) +
                                " points outside");
    }
}

// each invalid argument makes reach throw instead of running
void wrong_arguments_are_described(const std::string &b) {
    const NonlinearSys sys = van_der_pol();
    const Zonotope X0 = van_der_pol_start();
    check(test::throws([&] {
              sys.reach({.initial_set = X0, .t_final = 1.0}, alg::Linearization{.time_step = 0.0});
          }),
          b + ": time step 0");
    check(test::throws([&] {
              sys.reach({.initial_set = X0, .t_final = 10.0}, alg::Linearization{.time_step = 5.0});
          }),
          b + ": a step that is too large");
    const Zonotope wrong_dim(Tensor({1.0, 2.0, 3.0}), Tensor::eye(3));
    check(test::throws([&] {
              sys.reach({.initial_set = wrong_dim, .t_final = 1.0},
                        alg::Linearization{.time_step = 0.01});
          }),
          b + ": a set of another dimension");
    check(test::throws([&] {
              // zonotope_order = 0 is not a valid reduction order
              sys.reach(
                  {.initial_set = X0, .t_final = 1.0},
                  alg::Linearization{.time_step = 0.01, .taylor_terms = 4, .zonotope_order = 0});
          }),
          b + ": zonotope order 0");
    check(test::throws([&] {
              sys.reach({.initial_set = X0, .t_final = 1.0},
                        alg::Linearization{.time_step = 0.01, .tensor_order = 3});
          }),
          b + ": tensor order 3 without its orders");
}

/// A step too large for the Taylor series of a stiff system has no admissible order: refused for
/// the closed form and the float step.
void a_stiff_step_is_refused() {
    const NonlinearSys stiff(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{-1e5 * x[0] + 0.1 * x[0] * x[0]};
        },
        1);
    const Zonotope X0(Tensor({1.0}), Tensor({{0.1}}));
    for (const alg::LinearStep step : {alg::LinearStep::closed_form, alg::LinearStep::coralean}) {
        check(test::raises(
                  [&] {
                      (void)stiff.reach({.initial_set = X0, .t_final = 1.0},
                                        alg::Linearization{.time_step = 1.0, .linear_step = step});
                  },
                  Error::not_converged),
              "a stiff system: no admissible Taylor order, linear step " +
                  std::to_string(int(step)));
    }
}

/// x' = k x, whose linearization error is 0: only the sets show that a step is too large.
NonlinearSys scaled_system(double k) {
    return NonlinearSys([k](const std::vector<Expr> &x) { return std::vector<Expr>{k * x[0]}; }, 1);
}

/// alg::Linearization at tensor order 3 with the step size dt.
alg::Linearization third_order(double dt, alg::LinearStep step) {
    return {.time_step = dt,
            .tensor_order = 3,
            .error_order = 10,
            .intermediate_order = 50,
            .linear_step = step,
            .error_bound = alg::ErrorBound::loop};
}

/// Steps that are too large, whose sets were returned with NaN or infinite entries: refused by
/// reach and init_reach at tensor order 3 and by the polynomialization. A smaller step is finite.
void sets_that_are_not_finite_are_refused(const std::string &b) {
    const Zonotope X0(Tensor({1.0}), Tensor({{0.1}}));
    const auto refused = [&](const std::string &name, const NonlinearSys &sys, const auto &X,
                             const auto &a) {
        const ReachProblem<std::decay_t<decltype(X)>> p{.initial_set = X, .t_final = 1.0};
        check(test::raises([&] { (void)sys.reach(p, a); }, Error::reach_set_explosion),
              b + ": reach, " + name);
        check(test::raises([&] { (void)sys.init_reach(X, std::nullopt, a); },
                           Error::reach_set_explosion),
              b + ": init_reach, " + name);
    };
    for (const double k : {800.0, -1000.0}) {
        const NonlinearSys sys = scaled_system(k);
        const std::string name = "x' = " + std::to_string(int(k)) + " x, ";
        // the three linear steps from a zonotope, then the two algorithms on polynomial zonotopes
        for (const alg::LinearStep step :
             {alg::LinearStep::cora, alg::LinearStep::closed_form, alg::LinearStep::coralean}) {
            refused(name + "linear step " + std::to_string(int(step)), sys, X0,
                    third_order(1.0, step));
        }
        refused(name + "lin on a polynomial zonotope", sys, PolyZonotope(X0),
                third_order(1.0, alg::LinearStep::cora));
        refused(name + "poly", sys, PolyZonotope(X0), alg::Polynomialization{.time_step = 1.0});
    }
    // the default options: x' = 1e308 overflows in the first step
    const NonlinearSys constant(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{1e308 + 0 * x[0]}; }, 1);
    refused("the default options", constant, X0, alg::Linearization{.time_step = 1.0});
    // e^{-1} after ten steps of 1e-4
    const NonlinearSys decay = scaled_system(-1000);
    const Tensor lin =
        decay.reach({.initial_set = X0, .t_final = 1e-3}, third_order(1e-4, alg::LinearStep::cora))
            .time_point.back()
            .center();
    const Tensor poly =
        decay
            .reach(ReachProblem<PolyZonotope>{.initial_set = PolyZonotope(X0), .t_final = 1e-3},
                   alg::Polynomialization{.time_step = 1e-4})
            .time_point.back()
            .center();
    check(test::close(lin, {std::exp(-1.0)}, 1e-6) && test::close(poly, {std::exp(-1.0)}, 1e-6),
          b + ": finite with a smaller step");
}

/// post refuses the step at which x' = 800 x overflows: e^{80 k} is finite up to k = 8.
void post_refuses_a_set_that_is_not_finite(const std::string &b) {
    const NonlinearSys sys = scaled_system(800);
    const Zonotope X0(Tensor({1.0}), Tensor({{0.1}}));
    const auto overflows = [&](const std::string &name, const auto &X, const auto &a) {
        auto step = sys.init_reach(X, std::nullopt, a);
        for (int k = 1; k < 8; ++k) {
            step = sys.post(step, std::nullopt, a);
        }
        check(std::isfinite(step.time_point.center().item()), b + ": eight steps, " + name);
        check(test::raises([&] { (void)sys.post(step, std::nullopt, a); },
                           Error::reach_set_explosion),
              b + ": the ninth step, " + name);
    };
    const alg::Linearization lin = third_order(0.1, alg::LinearStep::cora);
    overflows("lin", X0, lin);
    overflows("lin on a polynomial zonotope", PolyZonotope(X0), lin);
    // the Taylor series of "poly" does not converge at A dt = 80: refused at the first step
    check(test::raises(
              [&] {
                  (void)sys.init_reach(PolyZonotope(X0), std::nullopt,
                                       alg::Polynomialization{.time_step = 0.1});
              },
              Error::reach_set_explosion),
          b + ": poly at a step without a convergent series");
}

/// An error that is NaN ends the loop of the error at once: at tensor order 2 it was repeated 10000
/// times and ended as not_converged.
void an_error_that_is_nan_is_refused() {
    const Zonotope X0(Tensor({1.0}), Tensor({{0.1}}));
    for (const alg::LinearStep step : {alg::LinearStep::closed_form, alg::LinearStep::coralean}) {
        const alg::Linearization a{
            .time_step = 1.0, .linear_step = step, .error_bound = alg::ErrorBound::loop};
        check(test::raises(
                  [&] { (void)scaled_system(-1000).reach({.initial_set = X0, .t_final = 1.0}, a); },
                  Error::reach_set_explosion, "the linearization error exploded"),
              "an error of NaN, linear step " + std::to_string(int(step)));
    }
}

/// An input set is refused (no inputs); with the checks off the sets are the same.
void checks_and_their_switch() {
    const NonlinearSys sys = NonlinearSys(
        [](const std::vector<Expr> &x) {
            {
                return std::vector<Expr>{{x[1], -x[0]}};
            }
        },
        2);
    const Zonotope X0 = Zonotope(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = X0, .input_set = X0, .t_final = 1},
                            alg::Linearization{.time_step = 0.1});
              },
              Error::not_supported),
          "reach: an input set");
    // a field of the problem that the system does not use is refused, not ignored
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = X0, .t_final = 1, .disturbance_set = X0},
                            alg::Linearization{.time_step = 0.1});
              },
              Error::not_supported),
          "reach: a disturbance set");
    const ReachProblem<> problem{.initial_set = X0, .t_final = 0.5};
    // the center of the last set, with the checks on and off
    const Tensor on =
        (sys.reach(problem, alg::Linearization{.time_step = 0.1}).time_point.back()).center();
    ChecksScope off(false);
    check(test::close(
              (sys.reach(problem, alg::Linearization{.time_step = 0.1}).time_point.back()).center(),
              on, 0),
          "reach: the same with the checks off");
}

/// Post continues init_reach, and refuses an error that is no column of the states.
void post_continues_init_reach() {
    const NonlinearSys sys = van_der_pol();
    const alg::Linearization alg{.time_step = 0.01};
    const NonlinearStep first = sys.init_reach(van_der_pol_start(), std::nullopt, alg);
    const NonlinearStep second = sys.post(first, std::nullopt, alg);
    check(second.time_point.dim() == 2, "post: a step of the states");
    NonlinearStep wrong = first;
    wrong.error = Tensor::zeros({3, 1});
    check(test::refuses([&] { sys.post(wrong, std::nullopt, alg); }, Error::dimension_mismatch,
                        "NonlinearSys.post"),
          "post: an error of three entries");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        a_linear_system_gives_the_linear_result(b);
        simulations_stay_in_the_enclosures(b);
        if (b == "eigen") {
            the_enclosure_stays_tight(b); // the slowest test, on one backend
        }
        the_zonotope_order_limits_the_generators(b);
        forced_simulations_stay_in_the_enclosures(b);
        wrong_arguments_are_described(b);
        sets_that_are_not_finite_are_refused(b);
        post_refuses_a_set_that_is_not_finite(b);
    });
    an_error_that_is_nan_is_refused();
    checks_and_their_switch();
    a_stiff_step_is_refused();
    post_continues_init_reach();
    return test::finish("nonlinearSys reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

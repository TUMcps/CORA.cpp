// test_nonlinear_sys_reach_inner_minkdiff - the algorithm "inner_minkdiff" of NonlinearSys::reach
//
// The sets just inside MATLAB CORA's of the jet engine (reachInner, 'minkdiff'), points of the
// inner sets that run backward into the initial set, the inner sets inside the outer ones of the
// same times, the exact result for a linear system, an input set, and the refused arguments.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/reachInner.m
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerMinkdiff.m
// CORA: contDynamics/@contDynamics/linReachInner.m
// PROPERTY: contDynamics/@nonlinearSys/reachInner.m
// PROPERTY: contDynamics/@nonlinearSys/private/priv_reachInnerMinkdiff.m
// PROPERTY: contDynamics/@contDynamics/linReachInner.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x1' = -x2 - 1.5 x1^2 - 0.5 x1^3 - 0.5, x2' = 3 x1 - x2 (CORA's jetEngine), or its time reversal.
NonlinearSys jet_engine(double sign = 1.0) {
    return NonlinearSys(
        [sign](const std::vector<Expr> &x) {
            return std::vector<Expr>{
                sign * (-x[1] - 1.5 * x[0] * x[0] - 0.5 * x[0] * x[0] * x[0] - 0.5),
                sign * (3 * x[0] - x[1])};
        },
        2);
}

/// The initial set of CORA's unit test: the box [0.9, 1.1]^2 as a polytope.
Polytope jet_start() { return Polytope(Interval(Tensor({0.9, 0.9}), Tensor({1.1, 1.1}))); }

/// The polytope as a problem with the horizon t.
ReachProblem<Polytope> jet_problem(double t) { return {.initial_set = jet_start(), .t_final = t}; }

/// Whether the box of S lies within [lo, hi] of the stored values, to tol.
bool box_is(const Set &S, const Tensor &lo, const Tensor &hi, double tol) {
    const Interval I = S->interval();
    const bool ok = test::close(I.inf(), lo, tol) && test::close(I.sup(), hi, tol);
    if (!ok) {
        std::cerr << "  got inf " << I.inf().data()[0] << " " << I.inf().data()[1] << " sup "
                  << I.sup().data()[0] << " " << I.sup().data()[1] << "\n";
    }
    return ok;
}

/// Whether the box of S lies in [lo, hi] and is at most 5e-4 smaller on each side.
bool lies_just_in(const Set &S, const Tensor &lo, const Tensor &hi) {
    const Interval I = S->interval();
    const bool in = Interval(lo, hi).contains(I.inf(), "exact", 1e-9).all() &&
                    Interval(lo, hi).contains(I.sup(), "exact", 1e-9).all();
    return in && box_is(S, lo, hi, 5e-4);
}

/// The points in the rows of V (p, n) simulated for time t by the system sys, the last states.
Tensor aux_simulate(const NonlinearSys &sys, const Tensor &V, double t) {
    return sys.simulate({.initial_state = V, .t_final = t}, alg::RungeKutta4{.time_step = 1e-3})
        .points()
        .back();
}

/// MATLAB CORA's boxes of the jet engine, dt = 0.01, tensor order 2 (reachInner, 'minkdiff'), whose
/// error is not proven: the proven sets lie inside and lose at most 5e-4, half a percent of them.
void the_sets_match_matlab_cora(const std::string &b) {
    const NonlinearSys sys = jet_engine();
    const alg::InnerMinkdiff alg{.time_step = 0.01};
    // after 10 steps
    const ReachSet<Set> R1 = sys.reach(jet_problem(0.1), alg);
    check(R1.time_point.size() == 11 && R1.time_interval.empty() && R1.completed, b + ": 10 steps");
    check(lies_just_in(R1.time_point[1], Tensor({0.8694602647426922, 0.9175074413323299}),
                       Tensor({1.0618806992391885, 1.1212602199488517})),
          b + ": the first set");
    check(lies_just_in(R1.time_point.back(), Tensor({0.6290960185776145, 1.0337394490549632}),
                       Tensor({0.7770002593635851, 1.2563177882289032})),
          b + ": the set at 0.1");
    // after 50 steps
    const ReachSet<Set> R5 = sys.reach(jet_problem(0.5), alg);
    check(lies_just_in(R5.time_point.back(), Tensor({-0.10524330207646121, 0.9431658254099973}),
                       Tensor({-0.0021571427579909707, 1.1231151092122236})),
          b + ": the set at 0.5");
}

/// Whether the support functions of S in six directions are the stored values, to tol.
bool support_is(const Set &S, const std::vector<double> &stored, double tol) {
    const std::vector<std::vector<double>> dirs = {{1, 0},  {0, 1},  {1, 1},
                                                   {1, -1}, {-1, 2}, {0.3, -0.7}};
    bool ok = true;
    for (std::size_t i = 0; i < dirs.size(); ++i) {
        ok = ok && std::abs(test::support(*S, dirs[i]) - stored[i]) <= tol;
    }
    return ok;
}

/// Tensor order 3 (CORA fixes the orders 1 and 100) and an input set, against MATLAB CORA.
void orders_and_inputs_match_matlab_cora(const std::string &b) {
    const ReachSet<Set> R3 = jet_engine().reach(
        jet_problem(0.1),
        alg::InnerMinkdiff{
            .time_step = 0.01, .tensor_order = 3, .error_order = 1, .intermediate_order = 100});
    // the sets at 0.1 of tensor order 3
    check(support_is(R3.time_point.back(),
                     {0.77946638098063892, 1.2572100038618674, 2.0206627215516066,
                      -0.29979087980932106, 1.7934063007792276, -0.52164016825878035},
                     1e-9),
          b + ": tensor order 3, the set at 0.1");
    // the forced van der Pol oscillator with an input set
    const NonlinearSys forced(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1);
    const ReachSet<Set> RU =
        forced.reach({.initial_set = Polytope(Interval(Tensor({1.35, 2.25}), Tensor({1.45, 2.35}))),
                      .input_set = Zonotope(Tensor({0.1}), Tensor({{0.02}})),
                      .t_final = 0.4},
                     alg::InnerMinkdiff{.time_step = 0.01});
    check(support_is(RU.time_point.back(),
                     {2.0109656197830894, 0.6384329731175703, 2.5896532367838558,
                      1.4861744993754966, -0.67435431743114504, 0.24211220123865551},
                     5e-4),
          b + ": the forced system, the set at 0.4");
}

/// A state of the inner set at t is reached from the initial set: run backward in time, a vertex
/// lands in X0 (the paper's guarantee: the inner approximation is a subset of the reachable set).
void points_run_backward_into_the_initial_set(const std::string &b) {
    const NonlinearSys back = jet_engine(-1.0);
    const ReachSet<Set> R =
        jet_engine().reach(jet_problem(0.5), alg::InnerMinkdiff{.time_step = 0.01});
    const Polytope X0 = jet_start();
    for (std::size_t k : {std::size_t(10), std::size_t(30), std::size_t(50)}) {
        // the vertices and twenty random points of the set
        cora::Rng rng(4);
        const Tensor V =
            Tensor::concat({R.time_point[k]->vertices(), R.time_point[k]->rand_point(20, rng)}, 0);
        const Tensor p = aux_simulate(back, V, 0.01 * double(k));
        check(X0.contains(p, "exact", 1e-6).all(),
              b + ": the vertices of step " + std::to_string(k) + " land in X0");
    }
}

/// The inner sets lie in the outer sets of the same times.
void the_inner_sets_lie_in_the_outer_ones(const std::string &b) {
    const NonlinearSys sys = jet_engine();
    const ReachSet<Set> in = sys.reach(jet_problem(0.5), alg::InnerMinkdiff{.time_step = 0.01});
    const ReachSet<> out =
        sys.reach({.initial_set = Zonotope(jet_start().interval()), .t_final = 0.5},
                  alg::Linearization{.time_step = 0.01});
    for (std::size_t k = 0; k < in.time_point.size(); k += 5) {
        check(out.time_point[k].contains(in.time_point[k]->vertices(), "exact", 1e-9).all(),
              b + ": the inner set at step " + std::to_string(k) + " is in the outer set");
    }
}

/// Without a linearization error the Minkowski difference is the exact image: x' = A x.
void a_linear_system_gives_the_exact_set(const std::string &b) {
    const Tensor A({{-0.1, 1.0}, {-1.0, -0.1}});
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{-0.1 * x[0] + x[1], -x[0] - 0.1 * x[1]};
        },
        2);
    const Zonotope X0(Tensor({1.0, 0.5}), Tensor({{0.1, 0.0}, {0.0, 0.2}}));
    const ReachSet<Set> R = sys.reach({.initial_set = Polytope(X0), .t_final = 1.0},
                                      alg::InnerMinkdiff{.time_step = 0.05});
    const Zonotope exact = X0.linear_map(A.expm());
    check(box_is(R.time_point.back(), exact.interval().inf(), exact.interval().sup(), 1e-9),
          b + ": the last set is e^A X0");
}

/// With an input set the center is the input: backward runs under it land in X0, and the sets
/// stay in the outer ones of the same times.
void an_input_set_is_the_center_input(const std::string &b) {
    const auto f = [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
        return std::vector<Expr>{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
    };
    const NonlinearSys sys(f, 2, 1);
    // its time reversal
    const NonlinearSys back(
        [&f](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            std::vector<Expr> d = f(x, u);
            for (Expr &e : d) {
                e = -1.0 * e;
            }
            return d;
        },
        2, 1);
    const Zonotope X0(Tensor({1.4, 2.3}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
    const Zonotope U(Tensor({0.1}), Tensor({{0.02}}));
    const ReachSet<Set> in =
        sys.reach({.initial_set = Polytope(X0), .input_set = U, .t_final = 0.4},
                  alg::InnerMinkdiff{.time_step = 0.01});
    // the vertices of the last set run backward under the center input
    const Tensor V = in.time_point.back()->vertices();
    const Tensor p = back.simulate({.initial_state = V, .input = Tensor({0.1}), .t_final = 0.4},
                                   alg::RungeKutta4{.time_step = 1e-3})
                         .points()
                         .back();
    check(Polytope(X0).contains(p, "exact", 1e-6).all(), b + ": the vertices land in X0");
    const ReachSet<> out = sys.reach({.initial_set = X0, .input_set = U, .t_final = 0.4},
                                     alg::Linearization{.time_step = 0.01});
    check(out.time_point.back().contains(V, "exact", 1e-9).all(), b + ": in the outer set");
}

/// The states are reached under the center of the input set, whatever its size.
void the_size_of_the_input_set_does_not_matter(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1);
    const auto last = [&](double radius) {
        const Zonotope U(Tensor({0.1}), Tensor({{radius}}));
        const ReachSet<Set> R = sys.reach(
            {.initial_set = Polytope(Interval(Tensor({1.35, 2.25}), Tensor({1.45, 2.35}))),
             .input_set = U,
             .t_final = 0.1},
            alg::InnerMinkdiff{.time_step = 0.01});
        return R.time_point.back()->interval();
    };
    const Interval small = last(0.0), large = last(0.5);
    check(test::close(small.inf(), large.inf(), 0.0) && test::close(small.sup(), large.sup(), 0.0),
          b + ": the center of the inputs alone");
}

/// A set that shrinks to nothing stops the run: the sets until then are returned.
void an_empty_set_stops_the_run(const std::string &b) {
    // a thin start set of the jet engine, with a step that is large for its curvature
    const Polytope thin(Interval(Tensor({0.9, 0.9}), Tensor({0.9001, 0.9001})));
    const ReachSet<Set> R = jet_engine().reach({.initial_set = thin, .t_final = 3.0},
                                               alg::InnerMinkdiff{.time_step = 0.1});
    check(!R.completed && R.time_point.size() < 31, b + ": the run stopped early");
    check(R.time_interval.empty(), b + ": no sets over the steps");
}

/// By name, and the refused arguments.
void names_and_checks(const std::string &b) {
    const NonlinearSys sys = jet_engine();
    const ReachSet<Set> R = sys.reach(jet_problem(0.05), "inner_minkdiff", {{"time_step", 0.01}});
    check(R.time_point.size() == 6, b + ": by name");
    // a zonotope algorithm cannot start from a polytope
    check(
        test::raises([&] { sys.reach(jet_problem(0.05), "linearization", {{"time_step", 0.01}}); },
                     Error::wrong_value),
        b + ": a zonotope algorithm for a polytope");
    check(test::raises([&] { sys.reach(jet_problem(0.05), alg::InnerMinkdiff{.time_step = 0.0}); },
                       Error::wrong_value),
          b + ": no time step");
    check(
        test::raises([&] { sys.reach(jet_problem(0.005), alg::InnerMinkdiff{.time_step = 0.01}); },
                     Error::wrong_value),
        b + ": a horizon below a step");
    check(test::raises(
              [&] {
                  sys.reach(jet_problem(0.05),
                            alg::InnerMinkdiff{.time_step = 0.01, .tensor_order = 3});
              },
              Error::wrong_value),
          b + ": tensor order 3 without its orders");
    // a polytope of another dimension, an input set without inputs and an unused field
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = Polytope(Tensor({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}})),
                             .t_final = 0.05},
                            alg::InnerMinkdiff{.time_step = 0.01});
              },
              Error::not_supported),
          b + ": a polytope of the wrong dimension");
    // an input set of a system without inputs
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = jet_start(),
                             .input_set = Zonotope(Tensor({0.0}), Tensor({{0.1}})),
                             .t_final = 0.05},
                            alg::InnerMinkdiff{.time_step = 0.01});
              },
              Error::not_supported),
          b + ": an input set without inputs");
    // a field the system does not use
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = jet_start(),
                             .t_final = 0.05,
                             .disturbance_set = Zonotope(Tensor({0.0, 0.0}), Tensor::eye(2))},
                            alg::InnerMinkdiff{.time_step = 0.01});
              },
              Error::not_supported),
          b + ": a field the system does not use");
}

/// The checks of the algorithm refuse a horizon below a step and an unbounded start set.
void the_algorithm_checks_its_problem(const std::string &b) {
    const NonlinearSys sys = jet_engine();
    const alg::InnerMinkdiff alg{.time_step = 0.01};
    check(test::raises([&] { alg.check(sys, jet_problem(0.005)); }, Error::wrong_value),
          b + ": a horizon below a step");
    const Polytope half(Tensor({{1.0, 0.0}}), Tensor({1.0}));
    check(test::raises([&] { alg.check(sys, {.initial_set = half, .t_final = 0.05}); },
                       Error::not_supported),
          b + ": an unbounded start set");
    alg.check(sys, jet_problem(0.05));
}

/// x' = (x2, 0): CORA's hull over the step holds (-0.6, 0), which is not reachable, as x2 = 0
/// keeps x1 in [-0.1, 0.1]; no set of the result holds it.
void no_set_holds_an_unreachable_state(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], 0.0 * x[0]}; }, 2);
    const ReachSet<Set> R =
        sys.reach({.initial_set = Polytope(Interval(Tensor({-0.1, -1.0}), Tensor({0.1, 1.0}))),
                   .t_final = 1.0},
                  alg::InnerMinkdiff{.time_step = 1.0});
    check(R.time_interval.empty() && R.time_point.size() == 2, b + ": two time points");
    for (const Set &S : R.time_point) {
        check(!S->contains(Tensor({-0.6, 0.0}), "exact", 1e-9).all(), b + ": not (-0.6, 0)");
    }
}

/// A linearization with a singular matrix (x1' = x2, x2' = 0.1 x2^2): the constant input solution
/// is a series; the states of the inner set run backward into the start set.
void a_singular_linearization_runs_backward(const std::string &b) {
    const auto field = [](double sign) {
        return NonlinearSys(
            [sign](const std::vector<Expr> &x) {
                return std::vector<Expr>{sign * x[1], sign * 0.1 * x[1] * x[1]};
            },
            2);
    };
    const Polytope X0(Interval(Tensor({0.9, 0.9}), Tensor({1.1, 1.1})));
    const ReachSet<Set> R = field(1.0).reach({.initial_set = X0, .t_final = 0.2},
                                             alg::InnerMinkdiff{.time_step = 0.01});
    check(R.time_point.size() == 21, b + ": the steps of the singular system");
    const NonlinearSys back = field(-1.0);
    for (std::size_t k : {std::size_t(5), std::size_t(20)}) {
        cora::Rng rng(5);
        const Tensor V =
            Tensor::concat({R.time_point[k]->vertices(), R.time_point[k]->rand_point(10, rng)}, 0);
        check(X0.contains(aux_simulate(back, V, 0.01 * double(k)), "exact", 1e-6).all(),
              b + ": the points of step " + std::to_string(k) + " land in X0");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_sets_match_matlab_cora(b);
        orders_and_inputs_match_matlab_cora(b);
        points_run_backward_into_the_initial_set(b);
        the_inner_sets_lie_in_the_outer_ones(b);
        a_linear_system_gives_the_exact_set(b);
        an_input_set_is_the_center_input(b);
        the_size_of_the_input_set_does_not_matter(b);
        an_empty_set_stops_the_run(b);
        names_and_checks(b);
        the_algorithm_checks_its_problem(b);
        a_singular_linearization_runs_backward(b);
        no_set_holds_an_unreachable_state(b);
    });
    return test::finish("nonlinear_sys reach inner_minkdiff");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

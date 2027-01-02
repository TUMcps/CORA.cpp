// test_nonlinear_sys_reach_inner_sets - the inner approximations of NonlinearSys::reach
//
// Points of the inner sets that run backward in time into the initial set (a jet engine, a
// brusselator, linear systems whose reachable set is known exactly), the inner sets in the outer
// ones, the counterexamples of CORA's algorithms (a rotation, a shear), input sets, one state, and
// the refused arguments.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/reachInner.m
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerScaling.m
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerProjection.m
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerParallelotope.m
// PROPERTY: contDynamics/@nonlinearSys/private/priv_reachInnerScaling.m
// PROPERTY: contDynamics/@nonlinearSys/private/priv_reachInnerProjection.m
// PROPERTY: contDynamics/@nonlinearSys/private/priv_reachInnerParallelotope.m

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
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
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

using Field = std::function<std::vector<Expr>(const std::vector<Expr> &)>;

/// The system x' = sign f(x) of n states.
NonlinearSys system_of(const Field &f, int64_t n, double sign = 1.0) {
    return NonlinearSys(
        [f, sign](const std::vector<Expr> &x) {
            std::vector<Expr> out = f(x);
            for (Expr &e : out) {
                e = Expr(sign) * e;
            }
            return out;
        },
        n);
}

/// x1' = 1 - 2 x1 + 1.5 x1^2 x2, x2' = x1 - 1.5 x1^2 x2.
std::vector<Expr> brusselator(const std::vector<Expr> &x) {
    return {1 - 2 * x[0] + 1.5 * x[0] * x[0] * x[1], x[0] - 1.5 * x[0] * x[0] * x[1]};
}

/// The rotation x1' = -x2, x2' = x1.
std::vector<Expr> rotation(const std::vector<Expr> &x) { return {-x[1], x[0]}; }

/// The shear x1' = 200 x2, x2' = 0.
std::vector<Expr> shear(const std::vector<Expr> &x) { return {200 * x[1], Expr(0.0) * x[0]}; }

/// The box [lo, hi] as a polytope.
Polytope box(const Tensor &lo, const Tensor &hi) { return Polytope(Interval(lo, hi)); }

/// The points in the rows of V (p, n) simulated for time t by sys, the last states.
Tensor aux_simulate(const NonlinearSys &sys, const Tensor &V, double t) {
    return sys.simulate({.initial_state = V, .t_final = t}, alg::RungeKutta4{.time_step = 1e-3})
        .points()
        .back();
}

/// Whether every sampled state of the set S runs back into X0 in the time t; an empty S is a
/// failure unless allowed.
bool runs_back(const Field &f, const Set &S, double t, const Polytope &X0, int seed) {
    if (S->representsa("emptySet")) {
        std::cerr << "  the set is empty\n";
        return false;
    }
    Rng rng(seed);
    const Tensor V = S->rand_point(60, rng);
    const Tensor p = t > 0 ? aux_simulate(system_of(f, X0.dim(), -1.0), V, t) : V;
    return X0.contains(p, "exact", 1e-7).all();
}

/// The sets of all step times and steps that are not empty run back, at their times.
bool all_run_back(const Field &f, const ReachSet<Set> &R, const Polytope &X0, int seed) {
    bool ok = true;
    for (std::size_t k = 1; k < R.time_point.size(); ++k) {
        if (!R.time_point[k]->representsa("emptySet")) {
            ok = ok && runs_back(f, R.time_point[k], double(k) * R.time_step, X0, seed);
        }
    }
    // a set over a step holds states of every time of the step
    for (std::size_t k = 0; k < R.time_interval.size(); ++k) {
        if (!R.time_interval[k]->representsa("emptySet")) {
            ok = ok && runs_back(f, R.time_interval[k], double(k) * R.time_step, X0, seed) &&
                 runs_back(f, R.time_interval[k], double(k + 1) * R.time_step, X0, seed);
        }
    }
    return ok;
}

/// The inner sets of the three algorithms hold reached states only.
void points_run_backward_into_the_initial_set(const std::string &b) {
    const NonlinearSys sys = system_of(brusselator, 2);
    const Polytope X0 = box(Tensor({0.9, 0.0}), Tensor({1.0, 0.1}));
    const ReachProblem<Polytope> problem{.initial_set = X0, .t_final = 0.5};
    const ReachSet<Set> S = sys.reach(
        problem, alg::InnerScaling{.time_step = 0.05, .time_step_inner = 0.25, .splits = 2});
    check(S.time_point.size() == 3 && all_run_back(brusselator, S, X0, 1), b + ": scaling");
    const ReachSet<Set> P = sys.reach(problem, alg::InnerProjection{.time_step = 0.05});
    check(P.time_point.size() == 11 && P.time_interval.size() == 10, b + ": 10 steps");
    check(!P.time_point.back()->representsa("emptySet") && all_run_back(brusselator, P, X0, 2),
          b + ": projection");
    const ReachSet<Set> Q = sys.reach(problem, alg::InnerParallelotope{.time_step = 0.05});
    check(!Q.time_point.back()->representsa("emptySet") && all_run_back(brusselator, Q, X0, 3),
          b + ": parallelotope");
    // and lie in the outer sets of the same times
    for (const ReachSet<Set> *R : {&S, &P, &Q}) {
        check(R->outer_time_point.size() == R->time_point.size(), b + ": an outer set per set");
        const Set &last = R->time_point.back();
        Rng rng(7);
        check(R->outer_time_point.back().contains(last->rand_point(40, rng), "exact", 1e-9).all(),
              b + ": inside the outer set");
    }
}

/// A rotation: the boxes of CORA's projection hold unreachable corners, ours do not; the
/// parallelotope is almost the whole set.
void a_rotation_keeps_the_inner_box_inside(const std::string &b) {
    const NonlinearSys sys = system_of(rotation, 2);
    const Polytope X0 = box(Tensor({-0.1, -0.1}), Tensor({0.1, 0.1}));
    const ReachProblem<Polytope> problem{.initial_set = X0, .t_final = 0.6};
    const ReachSet<Set> P = sys.reach(problem, alg::InnerProjection{.time_step = 0.05});
    check(all_run_back(rotation, P, X0, 4), b + ": the boxes are inside");
    // the projections alone: each side is the range of its component, the box is too large
    const ReachSet<Set> R =
        sys.reach(problem, alg::InnerProjection{.time_step = 0.05, .projections = true});
    const Interval I = R.time_point.back()->interval();
    const double range = 0.1 * (std::cos(0.6) + std::sin(0.6));
    check(test::close(I.sup(), Tensor({range, range}), 1e-5), b + ": the range of a component");
    // the parallelotope of a linear system is the reachable set itself
    const ReachSet<Set> Q = sys.reach(problem, alg::InnerParallelotope{.time_step = 0.05});
    check(all_run_back(rotation, Q, X0, 5), b + ": parallelotope");
    const Interval J = Q.time_point.back()->interval();
    check(test::close(J.sup(), Tensor({range, range}), 5e-3), b + ": nearly exact");
}

/// A shear, where CORA's parallelotope takes one factor for both components: the box
/// [-19.9, 19.9] x [-0.1, 0.1] holds (19.9, -0.1), which no state reaches.
void a_shear_takes_one_factor_per_component(const std::string &b) {
    const NonlinearSys sys = system_of(shear, 2);
    const Polytope X0 = box(Tensor({-0.1, -0.1}), Tensor({0.1, 0.1}));
    const ReachProblem<Polytope> problem{.initial_set = X0, .t_final = 1.0};
    const ReachSet<Set> Q =
        sys.reach(problem, alg::InnerParallelotope{.time_step = 0.01, .taylor_terms = 10});
    const Set &last = Q.time_point.back();
    check(last->representsa("emptySet") || !last->contains(Tensor({19.9, -0.1})).all(),
          b + ": not the unreachable state");
    check(runs_back(shear, last, 1.0, X0, 6) || last->representsa("emptySet"), b + ": inside");
}

/// A parallelotope as the initial set, and one state.
void parallelotopes_and_one_state(const std::string &b) {
    const NonlinearSys sys = system_of(brusselator, 2);
    const Zonotope Z(Tensor({0.95, 0.05}), Tensor({{0.04, 0.01}, {-0.01, 0.03}}));
    const Polytope X0{Z.polytope()};
    const ReachProblem<Polytope> problem{.initial_set = X0, .t_final = 0.3};
    const ReachSet<Set> P = sys.reach(problem, alg::InnerProjection{.time_step = 0.1});
    const ReachSet<Set> Q = sys.reach(problem, alg::InnerParallelotope{.time_step = 0.1});
    const ReachSet<Set> S = sys.reach(problem, alg::InnerScaling{.time_step = 0.1, .splits = 2});
    check(all_run_back(brusselator, P, X0, 8), b + ": projection");
    check(!Q.time_point.back()->representsa("emptySet") && all_run_back(brusselator, Q, X0, 9),
          b + ": parallelotope");
    check(all_run_back(brusselator, S, X0, 10), b + ": scaling");
    // x' = x^2 from [0.5, 0.6]: x(t) = x0 / (1 - t x0)
    const Field square_field = [](const std::vector<Expr> &x) {
        return std::vector<Expr>{x[0] * x[0]};
    };
    const NonlinearSys one = system_of(square_field, 1);
    const Polytope Y0 = box(Tensor({0.5}), Tensor({0.6}));
    const ReachProblem<Polytope> scalar{.initial_set = Y0, .t_final = 0.5};
    for (const ReachSet<Set> &R :
         {one.reach(scalar, alg::InnerProjection{.time_step = 0.05}),
          one.reach(scalar, alg::InnerParallelotope{.time_step = 0.05}),
          one.reach(scalar, alg::InnerScaling{.time_step = 0.05, .splits = 4})}) {
        const Interval I = R.time_point.back()->interval();
        const double lo = 0.5 / 0.75;
        const double hi = 0.6 / 0.7;
        check(I.inf().data()[0] >= lo - 1e-9 && I.sup().data()[0] <= hi + 1e-9, b + ": inside");
        check(I.sup().data()[0] - I.inf().data()[0] > 0.5 * (hi - lo), b + ": and not small");
    }
}

/// x' = -x + u with a constant and an uncertain input.
void inputs_are_followed(const std::string &b) {
    const NonlinearSys sys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{-x[0] + u[0], -x[1]};
        },
        2, 1);
    const Polytope X0 = box(Tensor({0.9, 0.9}), Tensor({1.1, 1.1}));
    // u = 1: x1(t) = 1 + (x1(0) - 1) e^-t
    const Zonotope point(Tensor({1.0}), Tensor::zeros({0, 1}));
    const ReachProblem<Polytope> constant{.initial_set = X0, .input_set = point, .t_final = 0.5};
    const double e = std::exp(-0.5);
    const Interval exact(Tensor({1 - 0.1 * e, 0.9 * e}), Tensor({1 + 0.1 * e, 1.1 * e}));
    for (const ReachSet<Set> &R :
         {sys.reach(constant, alg::InnerScaling{.time_step = 0.1, .splits = 2}),
          sys.reach(constant, alg::InnerParallelotope{.time_step = 0.1})}) {
        const Interval I = R.time_point.back()->interval();
        check(exact.contains(I.inf(), "exact", 1e-9).all() &&
                  exact.contains(I.sup(), "exact", 1e-9).all(),
              b + ": inside the exact set of u = 1");
        check(I.half_width().data()[0] > 0.05 * e, b + ": and not small");
    }
    // u in [-0.1, 0.1]: the states reached under all signals lie in the set of u = 0
    const Zonotope U(Tensor({0.0}), Tensor({{0.01}}));
    const ReachProblem<Polytope> uncertain{.initial_set = X0, .input_set = U, .t_final = 0.5};
    const ReachSet<Set> Q = sys.reach(uncertain, alg::InnerParallelotope{.time_step = 0.1});
    const Interval J = Q.time_point.back()->interval();
    const Interval robust(Tensor({0.9 * e + 0.01 * (1 - e), 0.9 * e}),
                          Tensor({1.1 * e - 0.01 * (1 - e), 1.1 * e}));
    check(robust.contains(J.inf(), "exact", 1e-9).all() &&
              robust.contains(J.sup(), "exact", 1e-9).all(),
          b + ": reached under every input");
    // scaling reaches some state by one constant input per part: inside the union over u
    const ReachSet<Set> S =
        sys.reach(uncertain, alg::InnerScaling{.time_step = 0.25, .splits = 2, .inp_changes = 1});
    const Interval K = S.time_point.back()->interval();
    const Interval any(Tensor({0.9 * e - 0.01 * (1 - e), 0.9 * e}),
                       Tensor({1.1 * e + 0.01 * (1 - e), 1.1 * e}));
    check(any.contains(K.inf(), "exact", 1e-9).all() && any.contains(K.sup(), "exact", 1e-9).all(),
          b + ": inside the reachable set");
}

/// A wide set that no factor box can be proven for gives the empty set, not a wrong one; the share
/// scale_fac shrinks the set.
void empty_and_scaled_sets(const std::string &b) {
    const NonlinearSys sys = system_of(rotation, 2);
    const Polytope X0 = box(Tensor({-0.1, -0.1}), Tensor({0.1, 0.1}));
    const ReachProblem<Polytope> problem{.initial_set = X0, .t_final = 1.5707963267948966};
    // a quarter turn: each component needs the other factor, which the box has
    const ReachSet<Set> Q =
        sys.reach(problem, alg::InnerParallelotope{.time_step = 0.07853981633974483});
    check(!Q.time_point.back()->representsa("emptySet"), b + ": a quarter turn");
    const ReachSet<Set> all =
        sys.reach(problem, alg::InnerScaling{.time_step = 0.3141592653589793, .splits = 2});
    const ReachSet<Set> half = sys.reach(
        problem, alg::InnerScaling{.time_step = 0.3141592653589793, .splits = 2, .scale_fac = 0.5});
    const double wide = all.time_point.back()->interval().half_width().data()[0];
    const double small = half.time_point.back()->interval().half_width().data()[0];
    check(small < 0.7 * wide && small > 0.0, b + ": scale_fac");
}

/// The refused arguments of the three algorithms.
void invalid_arguments_are_refused(const std::string &b) {
    const NonlinearSys sys = system_of(rotation, 2);
    const Polytope X0 = box(Tensor({-0.1, -0.1}), Tensor({0.1, 0.1}));
    const Polytope flat = box(Tensor({-0.1, 0.0}), Tensor({0.1, 0.0}));
    const Polytope triangle(Tensor({{-1.0, 0.0}, {0.0, -1.0}, {1.0, 1.0}}),
                            Tensor({0.0, 0.0, 1.0}));
    const alg::InnerProjection proj{.time_step = 0.1};
    const alg::InnerScaling scale{.time_step = 0.1, .time_step_inner = 0.15};
    const Zonotope U(Tensor({0.0}), Tensor({{0.01}}));
    // the sets that are no parallelotope of full dimension, then the other arguments
    check(test::raises([&] { sys.reach({.initial_set = flat, .t_final = 0.2}, proj); },
                       Error::not_supported),
          b + ": a flat set");
    check(test::raises([&] { sys.reach({.initial_set = triangle, .t_final = 0.2}, proj); },
                       Error::not_supported),
          b + ": no parallelotope");
    check(
        test::raises([&] { sys.reach({.initial_set = X0, .input_set = U, .t_final = 0.2}, proj); },
                     Error::not_supported),
        b + ": inputs with projection");
    // wrong values
    check(test::raises([&] { sys.reach({.initial_set = X0, .t_final = 0.05}, proj); },
                       Error::wrong_value),
          b + ": a horizon below a step");
    check(test::raises([&] { sys.reach({.initial_set = X0, .t_final = 0.2}, scale); },
                       Error::wrong_value),
          b + ": time_step_inner no multiple");
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = X0, .t_final = 0.2},
                            alg::InnerScaling{.time_step = 0.1, .contractor = "box"});
              },
              Error::wrong_value),
          b + ": an unknown contractor");
    // by name, and with the checks off
    const ReachSet<Set> R =
        sys.reach({.initial_set = X0, .t_final = 0.2}, "inner_projection", {{"time_step", 0.1}});
    check(R.algorithm == "inner_projection" && R.time_point.size() == 3, b + ": by name");
    ChecksScope off(false);
    const ReachSet<Set> U0 = sys.reach({.initial_set = X0, .t_final = 0.2}, proj);
    check(U0.time_point.size() == 3, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        points_run_backward_into_the_initial_set(b);
        a_rotation_keeps_the_inner_box_inside(b);
        a_shear_takes_one_factor_per_component(b);
        parallelotopes_and_one_state(b);
        inputs_are_followed(b);
        empty_and_scaled_sets(b);
        invalid_arguments_are_refused(b);
    });
    return test::finish("nonlinear_sys reach inner sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

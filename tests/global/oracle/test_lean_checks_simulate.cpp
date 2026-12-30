// test_lean_checks_simulate - simulated trajectories against CORALean's reach sets
//
// simulate and simulate_random of nonlinear, parametric, stochastic, neural-network controlled and
// hybrid systems: the oracle encloses the exact solution from the same point and accepts the
// states of CORA.cpp within 1e-3 of it, says no on a moved state or another input, and checks a
// jump against its guard and reset. A violation that falsify reports for a hybrid automaton is
// checked in the same way, with a state inside the unsafe set by more than the tolerance.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSys/simulate.m [checked]
// ORACLE: contDynamics/@nonlinParamSys/simulate.m [checked]
// ORACLE: contDynamics/@linProbSys/simulate.m [checked]
// ORACLE: contDynamics/@neurNetContrSys/simulate.m [checked]
// ORACLE: contDynamics/@contDynamics/simulateRandom.m [checked]
// ORACLE: hybridDynamics/@location/simulate.m [checked]
// ORACLE: hybridDynamics/@hybridAutomaton/simulate.m [checked]
// ORACLE: hybridDynamics/@hybridAutomaton/simulateRandom.m [checked]
// ORACLE: hybridDynamics/@parallelHybridAutomaton/simulate.m [checked]
// ORACLE: hybridDynamics/@parallelHybridAutomaton/simulateRandom.m [checked]
// ORACLE: hybridDynamics/@hybridAutomaton/falsify.m [checked]
// ORACLE: contDynamics/@linearSysDT/simulateConstrained.m [checked]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "check_testing.h"
#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/lin_prob_sys/algorithms/exact_noise.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/neur_net_contr_sys/neur_net_contr_sys_fixture.h"
#include "dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton_testing.h"
#include "oracle_testing.h"
#include "simulate_check_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using tensor::Expr;
namespace oracle = test::oracle;
using namespace test::oracle::check_answer;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;
using State = std::vector<double>;

Vars aux_vars(int64_t from, int64_t count) {
    Vars out;
    for (int64_t i = 0; i < count; ++i) {
        out.push_back(Expr::var(int(from + i)));
    }
    return out;
}

Vars aux_field(const Vars &x, const Vars &u) {
    return {x[1] - 0.1 * x[0] * x[0], sin(x[0]) * u[0] - x[1]};
}

Vars aux_parametric(const Vars &x, const Vars &u, const Vars &p) {
    return {p[0] * x[1] + u[0], x[0] * x[1] - p[0] * x[0]};
}

/// The state of run r at time point k.
State aux_point(const Trajectory &T, int64_t k, int64_t r) {
    return T.points_at(k).slice(0, r, r + 1).data();
}

/// The input of run r at step k, from the inputs (M, K, m) of the trajectory.
State aux_input_at(const Trajectory &T, int64_t k, int64_t r) {
    const Tensor &u = *T.u();
    const int64_t i = std::min(r, u.size(0) - 1), j = std::min(k, u.size(1) - 1);
    return u.slice(0, i, i + 1).slice(1, j, j + 1).data();
}

/// The verdict on the segments of a run; wrong: also on the same with its last state moved.
void aux_check_run(const std::string &what, const Vars &f, int64_t m, const State &x0,
                   const Segments &segs, bool wrong = true) {
    holds(what, "global.checkTrajectory", trajectory_request(f, m, x0, segs));
    if (!wrong) {
        return;
    }
    Segments moved = segs;
    moved.list.back().x.at(0) += 0.01;
    refused(what + ", a moved state", "global.checkTrajectory",
            trajectory_request(f, m, x0, moved));
}

/// Every run of the trajectory under its constant input, a row of U (one for all, or one per run).
void aux_check_runs(const std::string &what, const Vars &f, int64_t m, const Trajectory &T,
                    const std::vector<State> &U) {
    for (int64_t r = 0; r < std::min<int64_t>(T.num_trajectories(), 2); ++r) {
        // every run is checked, the wrong answer once
        Segments segs;
        for (int64_t k = 0; k + 1 < T.num_steps(); ++k) {
            const State &u = U[std::min(std::size_t(r), U.size() - 1)];
            segs.add(T.t()[std::size_t(k + 1)] - T.t()[std::size_t(k)], u, aux_point(T, k + 1, r));
        }
        aux_check_run(what, f, m, aux_point(T, 0, r), segs, r == 0);
    }
}

/// The rows of a matrix (N, m).
std::vector<State> aux_rows(const Tensor &M) {
    std::vector<State> out;
    out.reserve(std::size_t(M.size(0)));
    for (int64_t i = 0; i < M.size(0); ++i) {
        out.push_back(M.slice(0, i, i + 1).data());
    }
    return out;
}

/// Whether every start and input of the runs lies in its box.
void aux_drawn(const std::string &what, const Trajectory &T, const Interval &X0,
               const Interval &U) {
    for (int64_t r = 0; r < T.num_trajectories(); ++r) {
        test::check(X0.contains(T.points_at(0).slice(0, r, r + 1).reshape({X0.dim()})),
                    what + ": a start outside its set");
        for (int64_t k = 0; k + 1 < T.num_steps(); ++k) {
            test::check(U.contains(Tensor::from_data(aux_input_at(T, k, r), {U.dim()})),
                        what + ": an input outside its set");
        }
    }
}


// The systems -------------------------------------------------------------------------------------

void aux_nonlinear(oracle::Random &rnd) {
    const NonlinearSys sys(aux_field, 2, 1);
    const Vars f = aux_field(aux_vars(0, 2), aux_vars(2, 1));
    const alg::RungeKutta4 options{.time_step = 1.0 / 32};
    const Tensor x0 = rnd.matrix(2, 2), u = rnd.point(1);
    const Trajectory T = sys.simulate({.initial_state = x0, .input = u, .t_final = 0.25}, options);
    aux_check_runs("nonlinearSys", f, 1, T, {u.data()});
    // another input than the simulated one
    Segments other;
    for (int64_t k = 0; k + 1 < T.num_steps(); ++k) {
        other.add(1.0 / 32, {u.data()[0] + 1}, aux_point(T, k + 1, 0));
    }
    refused("nonlinearSys, another input", "global.checkTrajectory",
            trajectory_request(f, 1, aux_point(T, 0, 0), other));

    // drawn starts and inputs
    const Zonotope X0(Tensor({0.75, 0.0}), Tensor({{0.25, 0.0}, {0.0, 0.5}})),
        U(Tensor({0.0}), Tensor({{1.0}}));
    Rng rng(11), again(11);
    const Trajectory R =
        sys.simulate_random({.initial_set = X0, .input_set = U, .t_final = 0.25}, options, 3, rng);
    // the draws of the run: the starts, then one input per run
    const Tensor starts = X0.rand_point(3, again), inputs = U.rand_point(3, again);
    test::check(starts.data() == R.points_at(0).data(), "nonlinearSys random: the starts");
    const Interval box(Tensor({0.5, -0.5}), Tensor({1.0, 0.5}));
    for (int64_t r = 0; r < 3; ++r) {
        test::check(box.contains(starts.slice(0, r, r + 1).reshape({2})) &&
                        std::abs(inputs.data()[std::size_t(r)]) <= 1,
                    "nonlinearSys random: a start or an input outside its set");
    }
    aux_check_runs("nonlinearSys random", f, 1, R, aux_rows(inputs));
}

void aux_parameters(oracle::Random &rnd) {
    const NonlinParamSys sys(aux_parametric, 2, 1, 1);
    // the parameter is a further input of the trees
    const Vars f = aux_parametric(aux_vars(0, 2), aux_vars(2, 1), aux_vars(3, 1));
    const Tensor x0 = rnd.matrix(1, 2), u = rnd.point(1), p = rnd.point(1);
    const Trajectory T =
        sys.simulate({.initial_state = x0, .input = u, .t_final = 0.25, .parameter = p});
    State in = u.data();
    in.push_back(p.data()[0]);
    aux_check_runs("nonlinParamSys", f, 2, T, {in});
}

void aux_noise(oracle::Random &rnd) {
    const LinProbSys sys(Tensor({{-1.0, 2.0}, {0.0, -0.5}}), Tensor({{0.0}, {1.0}}),
                         Tensor({{0.1, 0.0}, {0.0, 0.2}}));
    const Vars x = aux_vars(0, 2), u = aux_vars(2, 1);
    const Vars f{-1.0 * x[0] + 2.0 * x[1], -0.5 * x[1] + u[0]};
    const double h = 1.0 / 32;
    const Tensor x0 = rnd.matrix(1, 2), in = rnd.point(1);
    Rng rng(7), again(7);
    const Trajectory T = sys.simulate({.initial_state = x0, .input = in, .t_final = 0.25},
                                      alg::ExactNoise{.time_step = h}, rng);
    // the noise of every step, drawn again, and the step without it
    const Tensor N = sys.noise_covariance(h);
    const Tensor G =
        ProbZonotope::from_covariance(Zonotope(N.zeros_like({2}), N.zeros_like({0, 2})), N)
            .generators();
    Segments segs;
    for (int64_t k = 0; k + 1 < T.num_steps(); ++k) {
        const State w = Tensor::from_data(again.normal(2, 1.0), {1, 2}).matmul(G).data();
        State end = aux_point(T, k + 1, 0);
        for (std::size_t i = 0; i < end.size(); ++i) {
            end[i] -= w[i];
        }
        segs.add(h, in.data(), end, aux_point(T, k, 0));
    }
    aux_check_run("linProbSys", f, 1, aux_point(T, 0, 0), segs);
}

void aux_network() {
    const NeurNetContrSys sys(fixture::plant(), fixture::network(), 1.0 / 32);
    const Vars x = aux_vars(0, 2), u = aux_vars(2, 2);
    const Vars f{x[1] + u[1], (1.0 - x[0] * x[0]) * x[1] - x[0] + u[0]};
    const Tensor x0({{1.4, 2.3}}), ext({{0.01}});
    const Trajectory T = sys.simulate(x0, ext, 0.125, 1.0 / 32);
    // the network's output at the start of each control period is held over it
    Segments segs;
    for (int64_t k = 0; k + 1 < T.num_steps(); ++k) {
        State in = fixture::network().evaluate(T.points_at(k)).data();
        in.push_back(0.01);
        segs.add(1.0 / 32, in, aux_point(T, k + 1, 0));
    }
    aux_check_run("neurNetContrSys", f, 2, aux_point(T, 0, 0), segs);
}


// The hybrid automata -----------------------------------------------------------------------------

/// A location as the test knows it: the flow x' = f(x, u), the guards (row and offset of a
/// hyperplane) and their targets, and the linear reset of each.
struct Mode {
    Vars flow;
    struct Jump {
        State a;
        double b;
        std::vector<State> A;
        State c;
        int64_t target;
    };
    std::vector<Jump> jumps;
};

/// The flow from x after t under u by small Runge-Kutta steps: a witness that the oracle checks.
State aux_flow(const Vars &f, State x, const State &u, double t) {
    // classical Runge-Kutta steps of one size
    const int steps = 64;
    const double h = t / steps;
    const auto slope = [&](const State &at) {
        std::vector<double> in = at;
        in.insert(in.end(), u.begin(), u.end());
        State d;
        for (const Expr &e : f) {
            d.push_back(e.eval(in));
        }
        return d;
    };
    // the steps: four slopes and their weighted sum
    for (int s = 0; s < steps; ++s) {
        const auto shifted = [&](const State &d, double w) {
            State y = x;
            for (std::size_t i = 0; i < y.size(); ++i) {
                y[i] += w * d[i];
            }
            return y;
        };
        // the four slopes and their weighted sum
        const State k1 = slope(x), k2 = slope(shifted(k1, h / 2)), k3 = slope(shifted(k2, h / 2)),
                    k4 = slope(shifted(k3, h));
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        }
    }
    return x;
}

Json aux_jump_request(const Mode::Jump &j, const State &x, const State &y) {
    const auto n = int64_t(x.size());
    return Json::object()
        .set("n", Json(n))
        .set("nAfter", Json(int64_t(y.size())))
        .set("C", Json::array())
        .set("d", Json::array())
        .set("Ce", cora::lean::wire_rows(std::vector<State>{j.a}))
        .set("de", vec(State{j.b}))
        .set("A", cora::lean::wire_rows(j.A))
        .set("c", vec(j.c))
        .set("x", vec(x))
        .set("y", vec(y))
        .set("tol", num(kSimulationTol));
}

/// Every run of a hybrid trajectory: the steps within one visit of a location as the segments of
/// one request from the state at its start; a jump as the segment to the guard, the jump itself and
/// the segment from the state after it, which starts the next visit.
int aux_check_hybrid(const std::string &what, const std::vector<Mode> &modes, int64_t m,
                     const Trajectory &T) {
    int jumps = 0;
    for (int64_t r = 0; r < std::min<int64_t>(T.num_trajectories(), 2); ++r) {
        const auto mode = [&](int64_t at) {
            return std::size_t(T.locations()->slice(0, r, r + 1).slice(1, at, at + 1).item());
        };
        State start = aux_point(T, 0, r);
        Segments visit;
        for (int64_t k = 0; k + 1 < T.num_steps(); ++k) {
            const std::size_t l = mode(k), l1 = mode(k + 1);
            const double h = T.t()[std::size_t(k + 1)] - T.t()[std::size_t(k)];
            const State x = aux_point(T, k, r), y = aux_point(T, k + 1, r);
            const State u = aux_input_at(T, k, r);
            if (l == l1) {
                visit.add(h, u, y);
                continue;
            }
            // the jump of this step, and the time at which the flow meets its guard
            const auto jump =
                std::find_if(modes[l].jumps.begin(), modes[l].jumps.end(),
                             [&](const Mode::Jump &j) { return std::size_t(j.target) == l1; });
            test::check(jump != modes[l].jumps.end(), what + ": no such transition");
            const auto side = [&](const State &at) { return dot(jump->a, at) - jump->b; };
            double lo = 0, hi = h;
            const bool below = side(x) < 0;
            for (int i = 0; i < 50; ++i) {
                const double mid = (lo + hi) / 2;
                ((side(aux_flow(modes[l].flow, x, u, mid)) < 0) == below ? lo : hi) = mid;
            }
            // the states before and after the jump
            const State before = aux_flow(modes[l].flow, x, u, hi);
            State after = jump->c;
            for (std::size_t i = 0; i < after.size(); ++i) {
                after[i] += dot(jump->A[i], before);
            }
            visit.add(hi, u, before);
            aux_check_run(what + " to the guard", modes[l].flow, m, start, visit, false);
            holds(what + " jump", "global.checkJump", aux_jump_request(*jump, before, after));
            State off = before;
            off[0] += 0.01;
            refused(what + " off the guard or the reset", "global.checkJump",
                    aux_jump_request(*jump, off, after));
            start = after;
            visit = Segments{};
            visit.add(h - hi, u, y);
            ++jumps;
        }
        if (!visit.list.empty()) {
            aux_check_run(what, modes[mode(T.num_steps() - 1)].flow, m, start, visit, r == 0);
        }
    }
    return jumps;
}

/// A ball above the ground y = 0 that loses a quarter of its speed at each bounce; its flow is
/// y'' = u - 9.81.
HybridAutomaton aux_ball_automaton() {
    const LinearSys flow(Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor({{0.0}, {1.0}}));
    return HybridAutomaton(
        "ball", {Location("air", test::half({-1, 0}, 0),
                          {Transition(test::plane({1, 0}, 0),
                                      LinearReset(Tensor({{1.0, 0.0}, {0.0, -0.75}})), 0)},
                          flow, Tensor({0.0, -9.81}))});
}

/// The run of the ball with the input of every step: one request up to the ground, the jump, and
/// one after it. Returns the number of bounces.
int aux_check_ball(const Trajectory &T, const State &inputs) {
    const Vars x = aux_vars(0, 2), u = aux_vars(2, 1);
    const Vars f{x[1], u[0] - 9.81};
    // the jump keeps the location, so the bounce is the step in which the speed turns up
    State start = aux_point(T, 0, 0);
    Segments visit;
    int bounces = 0;
    for (int64_t k = 0; k + 1 < T.num_steps(); ++k) {
        const State a = aux_point(T, k, 0), b = aux_point(T, k + 1, 0);
        const double h = T.t()[std::size_t(k + 1)] - T.t()[std::size_t(k)];
        const State in{inputs[std::min(std::size_t(k), inputs.size() - 1)]};
        if (b[1] < a[1]) {
            visit.add(h, in, b);
            continue;
        }
        // the time of the fall from a to the ground
        const double g = 9.81 - in[0];
        const double t = (a[1] + std::sqrt(a[1] * a[1] + 2 * g * a[0])) / g;
        // the states before and after the bounce
        const State before = aux_flow(f, a, in, t), after{before[0], -0.75 * before[1]};
        visit.add(t, in, before);
        aux_check_run("ball to the ground", f, 1, start, visit);
        const Mode::Jump bounce{{1, 0}, 0, {{1, 0}, {0, -0.75}}, {0, 0}, 0};
        holds("bounce", "global.checkJump", aux_jump_request(bounce, before, after));
        refused("bounce without loss", "global.checkJump",
                aux_jump_request(bounce, before, {before[0], -before[1]}));
        start = after;
        visit = Segments{};
        visit.add(h - t, in, b);
        ++bounces;
    }
    aux_check_run("ball after the bounce", f, 1, start, visit, false);
    return bounces;
}

void aux_ball() {
    const Trajectory T = aux_ball_automaton().simulate({.initial_state = Tensor({{1.0, 0.0}}),
                                                        .t_final = 0.75,
                                                        .input = Tensor({0.0}),
                                                        .time_step = 1.0 / 16});
    test::check(aux_check_ball(T, {0.0}) == 1, "the ball bounces once");
}

/// The violation that falsify finds: the run from its start under its inputs is checked as a
/// simulation, and one of its states lies in the unsafe set by more than the tolerance.
void aux_falsify() {
    const HybridAutomaton ball = aux_ball_automaton();
    const Interval X0(Tensor({1.0, 0.0}), Tensor({1.2, 0.0})), U(Tensor({-1.0}), Tensor({1.0}));
    FalsifyProblem p;
    p.initial_set = X0.zonotope();
    p.input_set = U.zonotope();
    p.t_final = 1.5;
    // unsafe: higher than 0.4 after the time 0.7
    const specification::Specification high =
        specification::Specification::unsafe_set(
            Interval(Tensor({0.4, -100.0}), Tensor({100.0, 100.0})))
            .with_time(0.7, 1.5);
    FalsifyOptions options;
    options.algorithm = "monte_carlo";
    options.max_time = 60;
    const FalsifyResult found = falsify(ball, p, {high}, options);
    test::check(found.falsified, "falsify finds the height after the bounce");
    test::check(X0.contains(found.run.x0), "falsify: the start lies in its set");
    // the input of every step of the replay, from the pieces of the run
    const double h = 1.0 / 32;
    State inputs;
    for (double t = 0; t < p.t_final; t += h) {
        std::size_t piece = 0;
        const std::vector<double> begin = found.run.tu.data();
        while (piece + 1 < begin.size() && begin[piece + 1] <= t + 1e-9) {
            ++piece;
        }
        inputs.push_back(found.run.u.data()[piece]);
        test::check(std::abs(inputs.back()) <= 1, "falsify: an input outside its set");
    }
    const Trajectory T =
        ball.simulate({.initial_state = found.run.x0.expand_dims(0),
                       .t_final = p.t_final,
                       .input = Tensor::from_data(inputs, {int64_t(inputs.size()), 1}),
                       .time_step = h});
    test::check(aux_check_ball(T, inputs) >= 1, "the violating run bounces");
    // the highest state in the window of the specification
    State top{0.0, 0.0};
    for (int64_t k = 0; k < T.num_steps(); ++k) {
        const State at = aux_point(T, k, 0);
        if (T.t()[std::size_t(k)] >= 0.7 && at[0] > top[0]) {
            top = at;
        }
    }
    const auto inside = [&](const State &at) {
        return Json::object()
            .set("n", Json(int64_t{2}))
            .set("C", cora::lean::wire_rows(std::vector<State>{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}))
            .set("d", vec(State{-0.4, 100, 100, 100}))
            .set("x", vec(at))
            .set("tol", num(kSimulationTol));
    };
    holds("the violation", "global.checkInside", inside(top));
    refused("a state on the edge of the unsafe set", "global.checkInside", inside({0.4, 0.0}));
}


/// The thermostats, alone and composed.
void aux_thermostats() {
    const Vars x = aux_vars(0, 1), u = aux_vars(1, 1);
    const Vars on{-1.0 * x[0] + 3.0 + u[0]}, off{-1.0 * x[0]};
    // the flows and jumps of one thermostat
    const Mode::Jump up{{1}, 2, {{1}}, {0}, 1}, down{{1}, 1, {{1}}, {0}, 0};
    const std::vector<Mode> one{{on, {up}}, {off, {down}}};
    const HybridAutomaton A(
        "A", {Location("on", test::half({1}, 2),
                       {Transition(test::plane({1}, 2), LinearReset(Tensor::eye(1)), 1)},
                       LinearSys(test::m1(-1), test::m1(1)), Tensor({3.0})),
              Location("off", test::half({-1}, -1),
                       {Transition(test::plane({1}, 1), LinearReset(Tensor::eye(1)), 0)},
                       LinearSys(test::m1(-1)))});
    // from one start, then from drawn ones
    const Trajectory T = A.simulate({.initial_state = Tensor({{1.5}}),
                                     .t_final = 1.0,
                                     .input = Tensor({0.0}),
                                     .time_step = 1.0 / 16});
    test::check(aux_check_hybrid("hybridAutomaton", one, 1, T) >= 1, "the thermostat switches");
    Rng rng(5);
    const Trajectory R =
        A.simulate_random({.initial_set = Zonotope(Tensor({1.5}), Tensor({{0.25}})),
                           .t_final = 0.5,
                           .input_set = {Zonotope(Tensor({0.0}), Tensor({{0.1}}))}},
                          2, rng, 1.0 / 16);
    aux_drawn("hybridAutomaton random", R, Interval(Tensor({1.25}), Tensor({1.75})),
              Interval(Tensor({-0.1}), Tensor({0.1})));
    aux_check_hybrid("hybridAutomaton random", one, 1, R);

    // the two composed: location l1 + 2 l2
    const Vars z = aux_vars(0, 2), v = aux_vars(2, 1);
    const std::vector<Expr> ax{-1.0 * z[0] + 3.0 + v[0], -1.0 * z[0]};
    const std::vector<Expr> by{-1.0 * z[1] + 4.0 + 0.5 * z[0], -0.5 * z[1] + 0.5 * z[0]};
    // the jumps of either component, both with the identity reset
    const std::vector<State> I{{1, 0}, {0, 1}};
    std::vector<Mode> modes;
    for (int l2 = 0; l2 < 2; ++l2) {
        for (int l1 = 0; l1 < 2; ++l1) {
            modes.push_back({{ax[std::size_t(l1)], by[std::size_t(l2)]},
                             {{{1, 0}, l1 == 0 ? 2.0 : 1.0, I, {0, 0}, (1 - l1) + 2 * l2},
                              {{0, 1}, l2 == 0 ? 3.0 : 1.5, I, {0, 0}, l1 + 2 * (1 - l2)}}});
        }
    }
    // the composed runs, from one start and from drawn ones
    const ParallelHybridAutomaton P = test::thermostats();
    const Trajectory Tp = P.simulate({.initial_state = Tensor({{1.5, 2.5}}),
                                      .start_locations = {0, 0},
                                      .t_final = 1.0,
                                      .input = Tensor({0.0}),
                                      .time_step = 1.0 / 16});
    test::check(aux_check_hybrid("parallelHybridAutomaton", modes, 1, Tp) >= 1,
                "the composed thermostats switch");
    Rng rp(6);
    const Trajectory Rp = P.simulate_random(
        {.initial_set = Zonotope(Tensor({1.5, 2.5}), Tensor({{0.25, 0.0}, {0.0, 0.25}})),
         .start_locations = {0, 0},
         .t_final = 0.5,
         .input_set = Zonotope(Tensor({0.0}), Tensor({{0.1}}))},
        2, rp, 1.0 / 16);
    aux_drawn("parallelHybridAutomaton random", Rp,
              Interval(Tensor({1.25, 2.25}), Tensor({1.75, 2.75})),
              Interval(Tensor({-0.1}), Tensor({0.1})));
    aux_check_hybrid("parallelHybridAutomaton random", modes, 1, Rp);
}


// The constrained inputs --------------------------------------------------------------------------

/// simulate_constrained without noise: each state is A x + B u + c of the one before, with its
/// input in the box U, checked as a jump with the reset [A B] from [x; u] under the rows of U.
void aux_constrained() {
    const LinearSysDT sys(Tensor({{1.0, 0.1}, {0.0, 1.0}}), Tensor::eye(2), Tensor({0.05, 0.0}),
                          std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                          0.1);
    const Zonotope U(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Zonotope target(Tensor({0.2, 0.0}), Tensor({{0.2, 0.0}, {0.0, 0.2}}));
    Rng rng(3);
    const Trajectory T = sys.simulate_constrained(Tensor({0.1, -0.1}), {target, target, target}, U,
                                                  std::nullopt, std::nullopt, rng);
    // each step as a jump from [x; u]
    const std::vector<double> x = T.x()->data(), u = T.u()->data();
    for (std::size_t k = 0; k < 3; ++k) {
        const State from{x[2 * k], x[2 * k + 1], u[2 * k], u[2 * k + 1]};
        State next{x[2 * k + 2], x[2 * k + 3]};
        // the rows of |u| <= 1 and the reset [A B]
        const auto request = [&](const State &y) {
            return Json::object()
                .set("n", Json(int64_t{4}))
                .set("nAfter", Json(int64_t{2}))
                .set("C", cora::lean::wire_rows(std::vector<State>{
                              {0, 0, 1, 0}, {0, 0, 0, 1}, {0, 0, -1, 0}, {0, 0, 0, -1}}))
                .set("d", vec(State{1, 1, 1, 1}))
                .set("Ce", Json::array())
                .set("de", Json::array())
                .set("A", cora::lean::wire_rows(std::vector<State>{{1, 0.1, 1, 0}, {0, 1, 0, 1}}))
                .set("c", vec(State{0.05, 0}))
                .set("x", vec(from))
                .set("y", vec(y))
                .set("tol", num(kSimulationTol));
        };
        holds("simulateConstrained", "global.checkJump", request(next));
        next[0] += 0.01;
        refused("simulateConstrained, a moved state", "global.checkJump", request(next));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("global.checkTrajectory")) {
        return test::finish("lean checks of simulations");
    }
    oracle::run("global.checkTrajectory", [](oracle::Random &rnd) {
        aux_nonlinear(rnd);
        aux_parameters(rnd);
        aux_noise(rnd);
        aux_network();
        aux_ball();
        aux_thermostats();
        aux_falsify();
        aux_constrained();
    });
    return test::finish("lean checks of simulations");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_hybrid_automaton_dynamics_encoding_milp - the mixed-integer encoding against simulation
//
// A simulated run whose jumps fall on the times is a point of the program: with its initial state
// and inputs fixed the solver finds its states and locations, and no other. A run moved out of its
// dynamics, its guards or its invariant is no point. Runs: the bouncing ball and random affine
// automata whose guards go through the states at chosen times (inputs, resets, self transitions,
// two transitions with the same ends), stepped by the exponential of the flow; and automata with a
// clock whose resets have inputs, against simulate.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: hybridDynamics/@hybridAutomaton/dynamicsEncodingMILP.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/milinprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using Status = MiLinProgResult::Status;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
int64_t solves = 0, variables = 0, integers = 0, nodes = 0;
double seconds = 0;

/// A run at the times: the states before the jumps, the locations after them and the inputs.
struct Run {
    std::vector<std::vector<double>> x, u;
    std::vector<int> location;
};

void fix(MiLinProg &p, int variable, double value) {
    p.lp.lb[std::size_t(variable)] = p.lp.ub[std::size_t(variable)] = value;
}

/// The program with the initial state and the inputs of the run fixed.
MiLinProg started(const HybridMilp &E, const Run &run) {
    MiLinProg p = E.program;
    for (std::size_t r = 0; r < run.x[0].size(); ++r) {
        fix(p, E.states[0][r], run.x[0][r]);
    }
    for (std::size_t i = 0; i < E.inputs.size(); ++i) {
        for (std::size_t k = 0; k < E.inputs[i].size(); ++k) {
            fix(p, E.inputs[i][k], run.u[i][k]);
        }
    }
    return p;
}

/// Fixes all states and locations of the run.
void fix_run(MiLinProg &p, const HybridMilp &E, const Run &run) {
    for (std::size_t i = 0; i < E.states.size(); ++i) {
        for (std::size_t r = 0; r < run.x[i].size(); ++r) {
            fix(p, E.states[i][r], run.x[i][r]);
        }
        for (std::size_t j = 0; j < E.locations[i].size(); ++j) {
            fix(p, E.locations[i][j], int(j) == run.location[i]);
        }
    }
}

MiLinProgResult solve(const MiLinProg &p) {
    const MiLinProgResult r = milinprog(p);
    ++solves;
    variables += p.lp.n;
    integers += int64_t(p.intcon.size());
    nodes += r.nodes;
    seconds += r.time;
    return r;
}

/// The run is a point, found from its start alone; moved runs are not.
void check_run(const HybridMilp &E, const Run &run, const std::string &what) {
    // the solver finds the run from the initial state and the inputs
    const MiLinProgResult r = solve(started(E, run));
    bool same = r.status == Status::optimal;
    for (std::size_t i = 0; same && i < run.x.size(); ++i) {
        for (std::size_t k = 0; k < run.x[i].size(); ++k) {
            same = same && std::abs(r.x[std::size_t(E.states[i][k])] - run.x[i][k]) < 1e-5;
        }
        for (std::size_t j = 0; j < E.locations[i].size(); ++j) {
            same = same && r.x[std::size_t(E.locations[i][j])] == double(int(j) == run.location[i]);
        }
    }
    check(same, what + ": the solver finds the run, " + to_string(r.status));
    // the whole run is feasible
    MiLinProg p = started(E, run);
    fix_run(p, E, run);
    check(solve(p).status == Status::optimal, what + ": the run is a point");
    // a state off its dynamics
    for (const std::size_t i : {std::size_t(1), run.x.size() - 1}) {
        Run moved = run;
        moved.x[i][0] += 0.05;
        p = started(E, moved);
        fix_run(p, E, moved);
        const MiLinProgResult m = solve(p);
        check(m.status == Status::infeasible, what + ": moved state, " + to_string(m.status));
    }
    // another location at a time
    if (E.locations[0].size() > 1) {
        for (std::size_t i = 0; i < run.x.size(); ++i) {
            Run moved = run;
            moved.location[i] = (moved.location[i] + 1) % int(E.locations[0].size());
            p = started(E, moved);
            fix_run(p, E, moved);
            const MiLinProgResult m = solve(p);
            check(m.status == Status::infeasible,
                  what + ": wrong location at " + std::to_string(i) + ", " + to_string(m.status));
        }
    }
}


// The bouncing ball -------------------------------------------------------------------------------

/// The ball with gravity 8, which from height 1 lands at t = 0.5 and 1.5, on the step 0.25.
HybridAutomaton ball(double floor_of_invariant) {
    const Transition bounce(
        Polytope(Tensor({{0.0, 1.0}}), test::vec({0.0}), Tensor({{1.0, 0.0}}), test::vec({0.0})),
        LinearReset(Tensor({{1.0, 0.0}, {0.0, -1.0}})), 0);
    const Location fall(
        "fall", Polytope(Tensor({{-1.0, 0.0}}), test::vec({-floor_of_invariant})), {bounce},
        LinearSys(Tensor({{0.0, 1.0}, {0.0, 0.0}}), Tensor::zeros({2, 1})), test::vec({0.0, -8.0}));
    return HybridAutomaton("ball", {fall});
}

void bouncing_ball() {
    const std::vector<double> t{0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2};
    const HybridMilpProblem problem{
        .t = t, .initial_set = Set(Interval(test::vec({0.5, -1}), test::vec({1.5, 1})))};
    const HybridMilp E = ball(0.0).dynamics_encoding_milp(problem, {.state_bound = 100});
    // the simulated run; the velocity before a bounce is the state x(i)
    const Trajectory s = ball(0.0).simulate({.initial_state = test::vec({1.0, 0.0}),
                                             .t_final = 2.0,
                                             .input = test::vec({0.0}),
                                             .time_step = 0.25});
    const std::vector<double> h{1, 0.75, 0, 0.75, 1, 0.75, 0, 0.75, 1};
    const std::vector<double> v{0, -2, -4, 2, 0, -2, -4, 2, 0};
    Run run;
    bool simulated = s.t().size() >= t.size();
    for (std::size_t i = 0; i < t.size(); ++i) {
        run.x.push_back({h[i], v[i]});
        run.u.push_back({0.0});
        run.location.push_back(0);
    }
    // the simulation gives the heights at the same times
    const std::vector<double> x = s.x()->data();
    for (std::size_t k = 0; k < s.t().size(); ++k) {
        const std::size_t i = std::size_t(std::llround(s.t()[k] / 0.25));
        if (std::abs(s.t()[k] - t[i]) < 1e-9) {
            simulated = simulated && std::abs(x[2 * k] - h[i]) < 1e-6;
        }
    }
    check(simulated, "ball: the simulation has these heights");
    run.u.pop_back();
    check_run(E, run, "ball");
    // without the bounce the ball falls through the floor: no point
    Run through = run;
    through.x[3] = {-1.25, -6};
    MiLinProg p = started(E, through);
    fix_run(p, E, through);
    check(solve(p).status == Status::infeasible, "ball: no run below the floor");
    // an invariant above the floor is left
    const HybridMilp high = ball(0.5).dynamics_encoding_milp(problem, {.state_bound = 100});
    p = started(high, run);
    fix_run(p, high, run);
    check(solve(p).status == Status::infeasible, "ball: out of the invariant");
    // the start that reaches the lowest height at t = 0.25 is found by the solver
    p = E.program;
    p.lp.f[std::size_t(E.states[1][0])] = 1;
    const MiLinProgResult r = solve(p);
    check(r.status == Status::optimal && r.fval < 1e-6, "ball: the least height at t = 0.25");
}


// Random automata ---------------------------------------------------------------------------------

/// Uniform numbers in [-r, r].
std::vector<double> draw(Rng &rng, std::size_t n, double r) { return rng.uniform(n, -r, r); }

/// A random automaton with three locations and the run that visits them on the chosen times.
void random_automaton(Rng &rng, int variant, const std::string &what) {
    const double dt = 0.25;
    const int N = 5, n = 2;
    // the flows and their exact steps x+ = Ad x + Bd u + cd
    std::vector<std::vector<double>> A, B, c, step;
    for (int j = 0; j < 3; ++j) {
        A.push_back(draw(rng, 4, 0.8));
        B.push_back(draw(rng, 2, 1.0));
        c.push_back(draw(rng, 2, 1.0));
        std::vector<double> M(16, 0.0);
        for (int r = 0; r < n; ++r) {
            for (int k = 0; k < n; ++k) {
                M[std::size_t(r) * 4 + std::size_t(k)] =
                    A[std::size_t(j)][std::size_t(r) * 2 + std::size_t(k)] * dt;
            }
            M[std::size_t(r) * 4 + 2] = B[std::size_t(j)][std::size_t(r)] * dt;
            M[std::size_t(r) * 4 + 3] = c[std::size_t(j)][std::size_t(r)] * dt;
        }
        step.push_back(Tensor::from_data(M, Shape{4, 4}).expm().data());
    }
    // jumps at the times 2 and 4: 0 -> 1 -> 2, or 0 -> 0 (self) -> 1
    const bool self = variant == 1;
    const std::vector<int> target{self ? 0 : 1, self ? 1 : 2};
    Run run;
    run.x.push_back(draw(rng, 2, 1.0));
    run.location.push_back(0);
    std::vector<std::vector<double>> normal, offset, H, g;
    // the run step by step, with a guard through the state at the jumps
    std::vector<double> x = run.x[0];
    int at = 0, jumps = 0;
    for (int i = 1; i <= N; ++i) {
        const std::vector<double> u = draw(rng, 1, 0.3), &E = step[std::size_t(at)];
        run.u.push_back(u);
        x = {E[0] * x[0] + E[1] * x[1] + E[2] * u[0] + E[3],
             E[4] * x[0] + E[5] * x[1] + E[6] * u[0] + E[7]};
        run.x.push_back(x);
        if (i == 2 || i == 4) {
            normal.push_back(draw(rng, 2, 1.0));
            offset.push_back({normal.back()[0] * x[0] + normal.back()[1] * x[1]});
            const bool identity = variant == 2 && jumps == 0;
            H.push_back(identity ? std::vector<double>{1, 0, 0, 1} : draw(rng, 4, 0.9));
            g.push_back(identity ? std::vector<double>{0, 0} : draw(rng, 2, 0.5));
            x = {H.back()[0] * x[0] + H.back()[1] * x[1] + g.back()[0],
                 H.back()[2] * x[0] + H.back()[3] * x[1] + g.back()[1]};
            at = target[std::size_t(jumps++)];
        }
        run.location.push_back(at);
    }
    // the automaton; variant 3 has a second transition with the same ends, whose guard is far
    const auto jump = [&](int k, int to, double shift) {
        return Transition(
            Polytope::equalities(Tensor::from_data(normal[std::size_t(k)], Shape{1, 2}),
                                 test::vec({offset[std::size_t(k)][0] + shift})),
            LinearReset(Tensor::from_data(H[std::size_t(k)], Shape{2, 2}), std::nullopt,
                        test::vec(g[std::size_t(k)])),
            to);
    };
    // two transitions, out of the locations the run visits
    std::vector<std::vector<Transition>> out(3);
    out[0].push_back(jump(0, target[0], 0));
    out[self ? 0 : 1].push_back(jump(1, target[1], 0));
    if (variant == 3) {
        out[0].push_back(jump(0, target[0], 40.0));
    }
    std::vector<Location> locations;
    locations.reserve(3);
    for (int j = 0; j < 3; ++j) {
        // the locations with their flows and boxes
        locations.emplace_back("l" + std::to_string(j),
                               Polytope(Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
                                        test::vec({30, 30, 30, 30})),
                               out[std::size_t(j)],
                               LinearSys(Tensor::from_data(A[std::size_t(j)], Shape{2, 2}),
                                         Tensor::from_data(B[std::size_t(j)], Shape{2, 1})),
                               test::vec(c[std::size_t(j)]));
    }
    std::vector<double> t;
    for (int i = 0; i <= N; ++i) {
        t.push_back(i * dt);
    }
    const HybridMilpProblem problem{
        .t = t,
        .initial_set = Set(Interval(test::vec({-1, -1}), test::vec({1, 1}))),
        .input_set = {Set(Zonotope(test::vec({0.0}), Tensor({{0.3}})))}};
    check_run(
        HybridAutomaton("random", locations).dynamics_encoding_milp(problem, {.state_bound = 100}),
        run, what);
}


// Resets with inputs ------------------------------------------------------------------------------

/// A location of the state (clock, x): the clock runs to `leave`, x follows a random flow; its
/// transition, taken when the clock is there, maps x by a random reset with inputs.
Location clocked(Rng &rng, int j, double leave) {
    std::vector<double> A(9, 0.0), B(6, 0.0), H{1, 0, 0, 0, 0, 0, 0, 0, 0}, G(6, 0.0);
    std::vector<double> c{1, 0, 0}, g(3, 0.0);
    // the rows of x: random, the clock is left as it is
    for (std::size_t r = 1; r < 3; ++r) {
        const std::vector<double> a = draw(rng, 2, 0.8), b = draw(rng, 2, 1.0);
        const std::vector<double> h = draw(rng, 2, 0.9), v = draw(rng, 2, 1.0);
        const std::vector<double> k = draw(rng, 2, 0.5);
        for (std::size_t i = 0; i < 2; ++i) {
            A[3 * r + 1 + i] = a[i];
            B[2 * r + i] = b[i];
            H[3 * r + 1 + i] = h[i];
            G[2 * r + i] = v[i];
        }
        c[r] = k[0];
        g[r] = k[1];
    }
    // the invariant and the guard are the clock at the time the run leaves
    const Tensor clock = Tensor({{1.0, 0.0, 0.0}});
    std::vector<Transition> out;
    if (j < 2) {
        out.emplace_back(Polytope::equalities(clock, test::vec({leave})),
                         LinearReset(Tensor::from_data(H, Shape{3, 3}),
                                     Tensor::from_data(G, Shape{3, 2}), test::vec(g)),
                         j + 1);
    }
    return Location("l" + std::to_string(j), Polytope(clock, test::vec({leave})), out,
                    LinearSys(Tensor::from_data(A, Shape{3, 3}), Tensor::from_data(B, Shape{3, 2})),
                    test::vec(c));
}

/// The encoding against simulate: jumps at the times 2 and 4 of six steps, inputs that differ
/// from step to step around a nominal input of one or two pieces.
void reset_inputs(Rng &rng, int pieces, const std::string &what) {
    const double dt = 0.25;
    const std::size_t N = 6;
    const HybridAutomaton HA("reset",
                             {clocked(rng, 0, 0.5), clocked(rng, 1, 1.0), clocked(rng, 2, 9.0)});
    const std::vector<double> nominal = draw(rng, 2 * std::size_t(pieces), 0.5);
    // a deviation per step, and the input that the simulation holds over it
    Run run;
    run.x.push_back({0.0});
    for (const double v : draw(rng, 2, 1.0)) {
        run.x[0].push_back(v);
    }
    std::vector<double> u;
    for (std::size_t i = 0; i < N; ++i) {
        run.u.push_back(draw(rng, 2, 0.3));
        const std::size_t piece = i * std::size_t(pieces) / N;
        u.push_back(nominal[2 * piece] + run.u[i][0]);
        u.push_back(nominal[2 * piece + 1] + run.u[i][1]);
    }
    const Trajectory s = HA.simulate({.initial_state = test::vec(run.x[0]),
                                      .t_final = double(N) * dt,
                                      .input = Tensor::from_data(u, Shape{int64_t(N), 2}),
                                      .time_step = dt});
    const std::vector<double> x = s.x()->data();
    check(x.size() == 3 * (N + 1) && std::isfinite(x.back()), what + ": the run reaches the end");
    for (std::size_t i = 1; i <= N; ++i) {
        run.x.push_back({x[3 * i], x[3 * i + 1], x[3 * i + 2]});
    }
    run.location = {0, 0, 1, 1, 2, 2, 2};
    // the times, the sets and the nominal input of the program
    std::vector<double> t;
    for (std::size_t i = 0; i <= N; ++i) {
        t.push_back(double(i) * dt);
    }
    const HybridMilpProblem problem{
        .t = t,
        .initial_set = Set(Interval(test::vec({0, -1, -1}), test::vec({0, 1, 1}))),
        .input_set = {Set(Interval(test::vec({-0.3, -0.3}), test::vec({0.3, 0.3})))},
        .input = {Tensor::from_data(nominal, Shape{int64_t(pieces), 2})}};
    check_run(HA.dynamics_encoding_milp(problem, {.state_bound = 100}), run, what);
}


// Errors ------------------------------------------------------------------------------------------

void errors() {
    const HybridAutomaton HA = ball(0.0);
    const Set X0(Interval(test::vec({0.5, -1}), test::vec({1.5, 1})));
    const auto raises = [&](const HybridMilpProblem &p, const HybridMilpOptions &o, Error::Id id) {
        return test::raises([&] { HA.dynamics_encoding_milp(p, o); }, id);
    };
    check(raises({.t = {0.0}, .initial_set = X0}, {}, Error::wrong_value), "one time");
    check(raises({.t = {0.0, 0.0}, .initial_set = X0}, {}, Error::wrong_value), "equal times");
    check(raises({.t = {0.0, 1.0}}, {}, Error::wrong_value), "no initial set");
    check(raises({.t = {0.0, 1.0}, .initial_set = X0, .start_location = 1}, {}, Error::wrong_value),
          "no such location");
    check(raises({.t = {0.0, 1.0}, .initial_set = X0, .input = {test::vec({1.0, 2.0})}}, {},
                 Error::dimension_mismatch),
          "an input of the wrong size");
    check(raises({.t = {0.0, 1.0}, .initial_set = X0}, {.state_bound = 0}, Error::wrong_value),
          "a bound of 0");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    errors();
    bouncing_ball();
    Rng rng(5);
    for (int k = 0; k < 16; ++k) {
        random_automaton(rng, k % 4, "random " + std::to_string(k));
    }
    for (int k = 0; k < 8; ++k) {
        reset_inputs(rng, 1 + k % 2, "reset with inputs " + std::to_string(k));
    }
    std::cout << "hybrid: " << solves << " programs, on average " << variables / solves
              << " variables, " << integers / solves << " integers, " << nodes << " nodes, "
              << seconds << " s\n";
    return test::finish("hybrid_automaton_dynamics_encoding_milp");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

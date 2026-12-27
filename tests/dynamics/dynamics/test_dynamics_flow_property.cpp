// test_dynamics_flow_property - the flows and runs of random systems against closed forms

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Tobias Ladner
// CORA: contDynamics/@linearSys/getfcn.m
// PROPERTY: contDynamics/@linearSys/getfcn.m
// PROPERTY: contDynamics/@linearSys/simulate.m
// PROPERTY: contDynamics/@nonlinearSys/getfcn.m
// PROPERTY: contDynamics/@nonlinearSys/simulate.m
// PROPERTY: contDynamics/@nonlinDASys/getfcn.m
// PROPERTY: contDynamics/@nonlinDASys/simulate.m
// PROPERTY: contDynamics/@neurNetContrSys/simulate.m
// PROPERTY: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/exact.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "record_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using cora::tensor::Expr;
using test::check;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// Every run of T is x(t) = e^{a t} x0 + (e^{a t} - 1) / a * v in coordinate i, of x' = a x + v.
void follows(const Trajectory &T, const std::vector<double> &x0, const std::vector<double> &a,
             const std::vector<double> &v, const std::string &what, double tol = 1e-6) {
    const std::vector<double> x = T.x()->data();
    const std::vector<double> &t = T.t();
    const std::size_t n = a.size(), runs = x0.size() / n;
    check(x.size() == runs * t.size() * n, what + ": a state per run, time and coordinate");
    for (std::size_t r = 0; r < runs; ++r) {
        for (std::size_t k = 0; k < t.size() && x.size() == runs * t.size() * n; ++k) {
            for (std::size_t i = 0; i < n; ++i) {
                const double grow = std::exp(a[i] * t[k]);
                const double want = grow * x0[r * n + i] + (grow - 1.0) / a[i] * v[i];
                check(test::close(x[(r * t.size() + k) * n + i], want, tol),
                      what + ": the exact run");
            }
        }
    }
    check(!t.empty() && test::close(t.back(), 1.0), what + ": the run reaches the final time");
}

/// Linear systems: the flow against loops over the entries, the runs of a diagonal system.
void linear(Rng &rng, const std::string &b) {
    const Tensor A = random(rng, {3, 3}), B = random(rng, {3, 2}), x = random(rng, {4, 3}),
                 u = random(rng, {4, 2});
    const std::vector<double> a = A.data(), in = B.data(), p = x.data(), w = u.data(),
                              f = LinearSys(A, B).dynamics(x, u).data();
    for (std::size_t k = 0; k < 4; ++k) {
        for (std::size_t i = 0; i < 3; ++i) {
            double want = in[2 * i] * w[2 * k] + in[2 * i + 1] * w[2 * k + 1];
            for (std::size_t j = 0; j < 3; ++j) {
                want += a[3 * i + j] * p[3 * k + j];
            }
            check(test::close(f[3 * k + i], want), b + ": linearSys: A x + B u");
        }
    }
    const std::vector<double> d{rng.uniform(-2.0, -0.5), rng.uniform(0.2, 1.0)};
    const LinearSys S(Tensor({{d[0], 0.0}, {0.0, d[1]}}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Tensor x0 = random(rng, {3, 2});
    const std::vector<double> v = rng.uniform(2, -1.0, 1.0);
    const SimulationProblem problem{.initial_state = x0, .input = test::vec(v), .t_final = 1.0};
    follows(S.simulate(problem, alg::Exact{.time_step = 0.125}), x0.data(), d, v,
            b + ": linearSys simulate");
    // the runs of random initial states and inputs start in R0 and stay between the extreme ones
    const sets::Interval R0(Tensor({1.0, 2.0}), Tensor({1.5, 2.5}));
    const sets::Interval U(Tensor({-0.1, -0.1}), Tensor({0.1, 0.1}));
    const ReachProblem<sets::Set> reach{
        .initial_set = sets::Set(R0), .input_set = sets::Zonotope(U), .t_final = 1.0};
    const Trajectory random_runs = S.simulate_random(reach, 20);
    const std::vector<double> r = random_runs.x()->data();
    const std::vector<double> &times = random_runs.t();
    check(random_runs.num_trajectories() * random_runs.num_samples() == 20,
          b + ": simulateRandom: 20 runs");
    for (std::size_t k = 0; k < r.size(); ++k) {
        const std::size_t i = k % 2, step = (k / 2) % times.size();
        const double grow = std::exp(d[i] * times[step]), gain = (grow - 1.0) / d[i] * 0.1;
        const double lo = grow * (i == 0 ? 1.0 : 2.0) - gain,
                     hi = grow * (i == 0 ? 1.5 : 2.5) + gain;
        check(r[k] >= lo - 1e-9 && r[k] <= hi + 1e-9,
              b + ": simulateRandom: between the extreme runs");
    }
}

/// Nonlinear and algebraic systems: the flow at random points, the runs of systems with a closed
/// solution.
void nonlinear(Rng &rng, const std::string &b) {
    const double a = rng.uniform(0.5, 2.0), c = rng.uniform(0.1, 0.4);
    const NonlinearSys S(
        [a](const Vars &x, const Vars &u) {
            return Vars{Expr(a) * x[0] * x[1] + u[0], sin(x[0]) - x[1] * x[1]};
        },
        2, 1);
    const Tensor x = random(rng, {4, 2}), u = random(rng, {4, 1});
    const std::vector<double> p = x.data(), w = u.data(), f = S.dynamics(x, u).data();
    for (std::size_t k = 0; k < 4; ++k) {
        check(test::close(f[2 * k], a * p[2 * k] * p[2 * k + 1] + w[k]) &&
                  test::close(f[2 * k + 1], std::sin(p[2 * k]) - p[2 * k + 1] * p[2 * k + 1]),
              b + ": nonlinearSys: f at a point");
    }
    // x' = c x^2 has x(t) = x0 / (1 - c x0 t)
    const NonlinearSys blow([c](const Vars &z) { return Vars{Expr(c) * z[0] * z[0]}; }, 1);
    const double x0 = rng.uniform(0.5, 1.5);
    const Trajectory T = blow.simulate({.initial_state = Tensor({{x0}}), .t_final = 1.0},
                                       alg::RungeKutta4{.time_step = 0.01});
    const std::vector<double> run = T.x()->data();
    const std::vector<double> &t = T.t();
    for (std::size_t k = 0; k < t.size(); ++k) {
        check(test::close(run[k], x0 / (1.0 - c * x0 * t[k]), 1e-7),
              b + ": nonlinearSys: the exact run");
    }
    // x' = -a x + y with 0 = y - c x is x' = (c - a) x, y = c x
    const NonlinDASys dae(
        [a](const Vars &z, const Vars &y, const Vars &) { return Vars{y[0] - Expr(a) * z[0]}; },
        [c](const Vars &z, const Vars &y, const Vars &) { return Vars{y[0] - Expr(c) * z[0]}; }, 1,
        1, 1);
    const Tensor at = random(rng, {3, 1}), y = random(rng, {3, 1});
    const std::vector<double> state = at.data(), algebraic = y.data(),
                              value = dae.dynamics(at, y, test::vec({0.0})).data();
    for (std::size_t k = 0; k < 3; ++k) {
        check(test::close(value[k], algebraic[k] - a * state[k]), b + ": nonlinDASys: f");
    }
    const Trajectory D =
        dae.simulate(test::vec({x0}), test::vec({0.0}), test::vec({0.0}), 1.0, alg::RungeKutta4{});
    follows(D, {x0}, {c - a}, {0.0}, b + ": nonlinDASys simulate");
    check(D.y() && test::close(D.y()->data().back(), c * D.x()->data().back(), 1e-8),
          b + ": nonlinDASys: the algebraic variable solves g");
}

/// A plant x' = u under the linear network u = k x: between two samples the control is held, so
/// x(k + 1) = (1 + k dt) x(k).
void controlled(Rng &rng, const std::string &b) {
    const double k = rng.uniform(-1.5, -0.5), dt = 0.25, x0 = rng.uniform(1.0, 2.0);
    const NonlinearSys plant([](const Vars &, const Vars &u) { return Vars{u[0]}; }, 1, 1);
    const nn::NeuralNetwork net({nn::Linear(Tensor({{k}}), test::vec({0.0}))});
    const Trajectory T =
        NeurNetContrSys(plant, net, dt).simulate(Tensor({{x0}}), std::nullopt, 1.0, 0.05);
    const std::vector<double> x = T.x()->data();
    const std::vector<double> &t = T.t();
    double held = x0, at = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        while (t[i] > at + dt + 1e-12) {
            held *= 1.0 + k * dt;
            at += dt;
        }
        check(test::close(x[i], held * (1.0 + k * (t[i] - at)), 1e-9),
              b + ": neurNetContrSys: the held control");
    }
    check(!t.empty() && test::close(t.back(), 1.0), b + ": neurNetContrSys: the final time");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(19);
        for (int k = 0; k < 2; ++k) {
            linear(rng, b);
            nonlinear(rng, b);
            controlled(rng, b);
        }
    });
    return test::finish("dynamics flow property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

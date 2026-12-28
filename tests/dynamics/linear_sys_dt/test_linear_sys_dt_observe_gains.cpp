// test_linear_sys_dt_observe_gains - the gains of the observers of linearSysDT, found by programs
//
// For a system with one state the P-radius of a gain is a function of two numbers, minimized here
// over a grid: the gains of PRad-A to PRad-E are as good. The amplification of a gain is the
// largest gain over the frequencies of the error system (bounded real lemma), computed here by a
// sweep, and no random gain is below that of the best. Every observer without a given gain, and
// ESO-C and ESO-D with one too, encloses the states of random runs. For the vehicle model of CORA
// the gain of Hinf-G is not worse than the one CORA computes with SDPT3. Systems without a
// contracting gain are refused.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_C.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_D.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_ESO_C.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_ESO_D.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_HinfG.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_NomG.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadA.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadB.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadC.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadD.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_gain_PRadE.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_ESO_C.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_ESO_D.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_gain_ESO_C.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_gain_ESO_D.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_gain_HinfG.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_gain_NomG.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_gain_PRadA.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_gain_PRadB.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_gain_PRadC.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_gain_PRadD.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_gain_PRadE.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_d.h"
#include "cora/dynamics/linear_sys_dt/algorithms/hinf_g.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/linear_sys_dt/algorithms/nom_g.h"
#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_d.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_e.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// One state ---------------------------------------------------------------------------------------

/// The data of x+ = a x + w, y = x + v with |w|, |v| <= 1.
ObserveData scalar(double a) {
    const Zonotope unit(Tensor({0.0}), Tensor({{1.0}}));
    return {Tensor({{a}}), Tensor({{1.0}}), {}, {}, unit, Set(unit), Set(unit)};
}

/// The squared P-radius of the gain l, least over a grid of rates: V = e^2 grows by at most
/// rate V + S w^2 + T v^2 iff f^2 / rate + w^2 / S + l^2 / T <= 1 for the factors f and w of e and
/// w; `total` is the least largest S + T with w^2 / S + l^2 / T = 1.
double radius(double f, double w, double l, PRadRule rule) {
    const double one = w * w + l * l,
                 both = (std::abs(w) + std::abs(l)) * (std::abs(w) + std::abs(l));
    const double total = rule == PRadRule::c ? both : rule == PRadRule::d ? 2.0 * one : one;
    double best = std::numeric_limits<double>::infinity();
    for (double rate = 0.0005; rate < 1.0; rate += 0.0005) {
        const double left = 1.0 - f * f / rate;
        best = left > 0.0 ? std::min(best, total / left / (1.0 - rate)) : best;
    }
    return best;
}

/// The gains of least P-radius of systems with one state, against a grid of gains.
void p_radius_of_one_state() {
    for (const double a : {0.5, 0.95, 1.3}) {
        for (const PRadRule rule : {PRadRule::b, PRadRule::c, PRadRule::d, PRadRule::e}) {
            const auto of = [&](double l) {
                return rule == PRadRule::e ? radius(a - l, 1.0, l, rule)
                                           : radius((1.0 - l) * a, 1.0 - l, l, rule);
            };
            double best = std::numeric_limits<double>::infinity();
            for (double l = -0.5; l < 1.5; l += 0.01) {
                best = std::min(best, of(l));
            }
            const double l = priv_observe_gain_p_rad(scalar(a), rule).item();
            check(of(l) <= best * 1.001, "P-radius, a = " + std::to_string(a) + ", rule " +
                                             std::to_string(int(rule)) +
                                             ", l = " + std::to_string(l));
        }
        check(test::close(priv_observe_gain_p_rad_a(scalar(a)),
                          priv_observe_gain_p_rad(scalar(a), PRadRule::b), 1e-9),
              "PRad-A of one output is PRad-B");
        check(std::abs(priv_observe_gain_nom_g(scalar(a)).item() - a) < 1e-5,
              "Nom-G of one state: the error is gone after a step");
    }
}


// Amplification -----------------------------------------------------------------------------------

/// The squared largest gain over the frequencies of e+ = M e + B b: of (z I - M)^-1 B, |z| = 1, as
/// real matrices of twice the size.
double sweep(const Tensor &M, const Tensor &B) {
    const int64_t n = M.shape()[0];
    const Tensor I = M.eye_like(n), none = B.zeros_like();
    const Tensor both =
        Tensor::concat({Tensor::concat({B, none}, 1), Tensor::concat({none, B}, 1)}, 0);
    double most = 0.0;
    for (int k = 0; k <= 4000; ++k) {
        const double angle = 2.0 * std::acos(0.0) * k / 4000.0;
        const Tensor re = I * std::cos(angle) - M, im = I * std::sin(angle);
        const Tensor z = Tensor::concat(
            {Tensor::concat({re, im.negative()}, 1), Tensor::concat({im, re}, 1)}, 0);
        const double gain = z.solve(both).svd()[1].max().item();
        most = std::max(most, gain * gain);
    }
    return most;
}

/// The factor of a given gain is the sweep's, and that of the best gain is not above it.
void amplification() {
    Rng rng(3);
    for (int k = 0; k < 6; ++k) {
        const int64_t n = 2 + k % 3;
        const Tensor A = Tensor::from_data(rng.normal(std::size_t(n * n), 0.4), {n, n});
        const Tensor C = Tensor::from_data(rng.normal(std::size_t(n), 1.0), {1, n});
        const Tensor E = Tensor::from_data(rng.normal(std::size_t(2 * n), 1.0), {n, 2});
        const Tensor F = Tensor({{0.5}}), I = Tensor::eye(n);
        const Amplification best = priv_least_amplification(A, C, E, F, I, std::nullopt);
        const auto of = [&](const Tensor &L) {
            return sweep(A - L.matmul(C), Tensor::concat({E, L.matmul(F).negative()}, 1));
        };
        check(std::abs(of(best.L) - best.g) < 1e-3 * best.g, "the factor of the best gain");
        // gains near it, as given ones
        for (int trial = 0; trial < 5; ++trial) {
            const Tensor L = best.L + Tensor::from_data(rng.normal(std::size_t(n), 0.05), {n, 1});
            const double g = of(L);
            check(g > best.g * (1.0 - 1e-3), "no better gain nearby");
            if ((A - L.matmul(C)).matmul(I).square().sum().item() < 0.9) {
                const double given = priv_least_amplification(A, C, E, F, I, L).g;
                check(std::abs(given - g) < 1e-3 * g, "the factor of a given gain");
            }
        }
    }
}

/// The factor does not depend on the last digits of the system: other platforms round differently.
void rounding() {
    Rng rng(7), noise(8);
    const Tensor F({{0.5}}), I = Tensor::eye(3);
    for (int k = 0; k < 4; ++k) {
        const Tensor A = Tensor::from_data(rng.normal(9, 0.4), {3, 3});
        const Tensor C = Tensor::from_data(rng.normal(3, 1.0), {1, 3});
        const Tensor E = Tensor::from_data(rng.normal(6, 1.0), {3, 2});
        const double g = priv_least_amplification(A, C, E, F, I, std::nullopt).g;
        for (int trial = 0; trial < 10; ++trial) {
            const Tensor near = A.multiply(Tensor::from_data(noise.normal(9, 2e-16), {3, 3}) + 1.0);
            const double again = priv_least_amplification(near, C, E, F, I, std::nullopt).g;
            check(std::abs(again - g) < 1e-6 * g, "the factor, rounded differently");
        }
    }
}

/// CORA's vehicle model: its gain of Hinf-G (R2024b, SDPT3) is close to the best.
void vehicle() {
    const Tensor A(
        {{0.9922748449450575, -0.008003062064085643}, {0.2889726943723335, 0.9299044703341978}});
    const Tensor C({{0.0, 15.0}}), E({{0.005, 0.0}, {0.0, 0.055}}), F({{0.1}}), I = Tensor::eye(2);
    const Tensor L({{0.0237082069}, {0.0658405143}});
    const double best = priv_least_amplification(A, C, E, F, I, std::nullopt).g,
                 cora = priv_least_amplification(A, C, E, F, I, L).g;
    check(best <= cora * (1.0 + 1e-6) && cora <= best * 1.01,
          "the vehicle: " + std::to_string(best) + " against CORA's " + std::to_string(cora));
}


// Observers ---------------------------------------------------------------------------------------

/// Three states, two outputs, two disturbances and two noise inputs, with an unstable mode.
LinearSysDT system() {
    return {Tensor({{0.9, 0.2, 0.0}, {-0.1, 1.05, 0.1}, {0.05, 0.0, 0.7}}),
            std::nullopt,
            Tensor({0.01, -0.02, 0.0}),
            Tensor({{1.0, 0.0, 0.5}, {0.0, 1.0, -0.3}}),
            std::nullopt,
            Tensor({0.1, -0.1}),
            Tensor({{1.0, 0.0}, {0.2, 0.5}, {0.0, 1.0}}),
            Tensor({{0.5, 0.1}, {0.0, 0.4}}),
            0.1};
}

/// A run of K steps from extreme points of the sets: the states and the measurements.
std::pair<std::vector<Tensor>, Tensor> run(const LinearSysDT &sys, const ObserveProblem &sets,
                                           int K, Rng &rng) {
    const auto draw = [&](const std::optional<Set> &S) {
        return (*S)->rand_point(1, "extreme", rng).matrix_transpose();
    };
    std::vector<Tensor> x, y;
    Tensor state = draw(sets.initial_set);
    for (int k = 0; k < K; ++k) {
        x.push_back(state.reshape({3}));
        y.push_back((sys.C()->matmul(state) + sys.k()->reshape({2, 1}) +
                     sys.F()->matmul(draw(sets.noise_set)))
                        .matrix_transpose());
        state = sys.A().matmul(state) + sys.c()->reshape({3, 1}) +
                sys.E()->matmul(draw(sets.disturbance_set));
    }
    return {x, Tensor::concat(y, 0)};
}

/// Every estimate of the observer holds the state, and the last one is bounded.
void encloses(const ObserveProblem &sets, const std::vector<alg::LinearObserve> &observers) {
    const LinearSysDT sys = system();
    Rng rng(5);
    for (int trial = 0; trial < 3; ++trial) {
        ObserveProblem problem = sets;
        const auto [x, y] = run(sys, sets, 40, rng);
        problem.measurements = y;
        for (const alg::LinearObserve &alg : observers) {
            const ReachSet<Set> R = sys.observe(problem, alg);
            bool all = R.time_point.size() == x.size();
            for (std::size_t k = 0; all && k < x.size(); ++k) {
                all = R.time_point[k]->contains(x[k], "exact", 1e-8).all();
            }
            check(all, R.algorithm + " encloses every state");
            const double width = R.time_point.back()->interval().ball_radius().max().item();
            check(width < 2.5,
                  R.algorithm + ": the estimates stay bounded, " + std::to_string(width));
        }
    }
}

/// The observers for zonotopes with the gains they compute.
void zonotopes() {
    ObserveProblem sets;
    sets.initial_set = Zonotope(Tensor({1.0, -0.5, 0.2}), Tensor::eye(3) * 0.4);
    sets.disturbance_set =
        Zonotope(Tensor({0.01, 0.0}), Tensor({{0.05, 0.0}, {0.01, 0.04}, {0.01, 0.01}}));
    sets.noise_set = Zonotope(Tensor({0.0, 0.02}), Tensor({{0.03, 0.01}, {0.0, 0.05}}));
    encloses(sets, {alg::PRadA{}, alg::PRadB{}, alg::PRadC{}, alg::PRadD{}, alg::PRadE{},
                    alg::NomG{}, alg::HinfG{}});
}

/// ESO-C and ESO-D with their gains and with a given one, also for flat disturbances.
void ellipsoids() {
    ObserveProblem sets;
    sets.initial_set = Ellipsoid(Tensor({1.0, -0.5, 0.2}), Tensor::eye(3) * 0.2);
    sets.disturbance_set = Ellipsoid(Tensor({0.0, 0.01}), Tensor({{0.004, 0.0}, {0.0, 0.002}}));
    sets.noise_set = Ellipsoid(Tensor({0.01, 0.0}), Tensor({{0.003, 0.001}, {0.001, 0.004}}));
    const Tensor L({{0.7, 0.2}, {-0.1, 0.8}, {0.1, 0.0}});
    encloses(sets, {alg::EsoC{}, alg::EsoD{}, alg::EsoC{.gain = L}, alg::EsoD{.gain = L}});
    // a disturbance in one direction
    sets.disturbance_set = Ellipsoid(Tensor({0.0, 0.0}), Tensor({{0.004, 0.0}, {0.0, 0.0}}));
    encloses(sets, {alg::EsoC{}, alg::EsoD{}});
}


// Refusals ----------------------------------------------------------------------------------------

/// An undetectable unstable mode, a gain that does not contract, sets of the wrong class.
void refusals() {
    const LinearSysDT sys(Tensor({{1.2, 0.0}, {0.0, 0.5}}), std::nullopt, std::nullopt,
                          Tensor({{0.0, 1.0}}), std::nullopt, std::nullopt, std::nullopt,
                          std::nullopt, 1.0);
    const Ellipsoid E2(Tensor::eye(2)), E1(Tensor::eye(1));
    const Zonotope Z2(Tensor({0.0, 0.0}), Tensor::eye(2)), Z1(Tensor({0.0}), Tensor::eye(1));
    const Tensor y({{0.0}, {0.0}});
    ObserveProblem zonotopes, balls;
    zonotopes.initial_set = Z2, zonotopes.disturbance_set = Z2, zonotopes.noise_set = Z1;
    balls.initial_set = E2, balls.disturbance_set = E2, balls.noise_set = E1;
    zonotopes.measurements = y, balls.measurements = y;
    // no gain contracts the first state
    for (const alg::LinearObserve &alg :
         std::vector<alg::LinearObserve>{alg::PRadA{}, alg::PRadB{}, alg::PRadC{}, alg::PRadD{},
                                         alg::PRadE{}, alg::NomG{}, alg::HinfG{}}) {
        check(test::raises([&] { (void)sys.observe(zonotopes, alg); }, Error::solver_issue),
              "undetectable");
    }
    check(test::raises([&] { (void)sys.observe(balls, alg::EsoC{}); }, Error::solver_issue),
          "undetectable, ESO-C");
    check(test::raises([&] { (void)sys.observe(balls, alg::EsoD{.gain = Tensor({{0.0}, {0.1}})}); },
                       Error::solver_issue),
          "a gain that does not contract");
    // the class of the sets, and the shape of a gain
    check(test::raises([&] { (void)sys.observe(zonotopes, alg::EsoD{}); }, Error::not_supported),
          "ESO-D with zonotopes");
    check(test::raises([&] { (void)sys.observe(balls, alg::EsoC{.gain = Tensor::eye(2)}); },
                       Error::dimension_mismatch),
          "a gain of the wrong shape");
    // the same with the checks off
    const ChecksScope off(false);
    const LinearSysDT fine(Tensor({{0.5}}), std::nullopt, std::nullopt, Tensor({{1.0}}),
                           std::nullopt, std::nullopt, std::nullopt, std::nullopt, 1.0);
    ObserveProblem one;
    one.initial_set = E1, one.disturbance_set = E1, one.noise_set = E1, one.measurements = y;
    check(fine.observe(one, alg::EsoD{}).time_point.size() == 2, "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    p_radius_of_one_state();
    amplification();
    rounding();
    vehicle();
    zonotopes();
    ellipsoids();
    refusals();
    return test::finish("linearSysDT observe gains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

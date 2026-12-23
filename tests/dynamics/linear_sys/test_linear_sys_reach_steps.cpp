// test_linear_sys_reach_steps - linear_sys reach: the time points are exact, the number of steps,
//
// a system that does not move, the verified float steps (linear_step = coralean), and the refusal
// of sets that are not finite

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys/linear_sys.h" // IWYU pragma: keep
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/linear_sys_testing.h"
#include "dynamics/linear_sys/matlab_reference.h"
#include "global/tensor/private/priv_entries_finite.h"
#include "global/tensor/toy_backend.h"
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
using test::check;
using test::close;
using namespace test::lin;
using matlab_reference::System;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The time-point sets are `e^{A k Δt} X0` exactly, so their support along `d` is the
/// initial set's along `e^{A k Δt}ᵀ d`, computed here on the host.
void time_points_are_exact(const std::string &b) {
    const System &s = matlab_reference::three_dimensional();
    const Eigen::MatrixXd A = host_matrix(s.A, 3, 3), G = host_matrix(s.G, 3, 3);
    const Eigen::VectorXd c = Eigen::Map<const Eigen::VectorXd>(s.c.data(), 3);
    const Eigen::VectorXd d = (Eigen::VectorXd(3) << 0.3, -1.0, 0.7).finished();
    const ReachSet<> r = LinearSys(system_matrix(s))
                             .reach({.initial_set = set_of(s), .t_final = 1.0},
                                    alg::Standard{.time_step = 0.2, .taylor_terms = 6});
    for (std::size_t k = 0; k < r.time_point.size(); ++k) {
        const Eigen::MatrixXd flow = (A * 0.2 * double(k)).exp();
        const Eigen::VectorXd back = flow.transpose() * d;
        const double want = back.dot(c) + (back.transpose() * G).cwiseAbs().sum();
        check(close(support(r.time_point[k], d), want, 1e-10),
              b + ": time point " + std::to_string(k));
    }
}

/// Without dynamics nothing moves, so every enclosure is the initial set itself.
void a_zero_system_stays_put(const std::string &b) {
    cora::Rng rng(5);
    const Zonotope X0 = Zonotope::generate_random(rng, 2, std::nullopt, 3);
    const Eigen::VectorXd d = Eigen::VectorXd::Ones(2);
    for (const std::string &algorithm : kAlgorithms) {
        const ReachSet<> r = LinearSys(Tensor::zeros({2, 2}))
                                 .reach({.initial_set = X0, .t_final = 2.0},
                                        test::lin::algorithm(algorithm, 0.5, 5));
        for (const Zonotope &Z : r.time_interval) {
            check(close(support(Z, d), support(X0, d), 1e-12),
                  b + ": a zero system's enclosure grew");
        }
    }
}

/// The last step is a full one even when `t_final` is not a multiple of the step.
void counts_steps_up(const std::string &b) {
    const System &s = matlab_reference::scalar();
    const LinearSys sys(system_matrix(s));
    check(sys.reach({.initial_set = set_of(s), .t_final = 0.25},
                    alg::Standard{.time_step = 0.1, .taylor_terms = 6})
                  .time_interval.size() == 3,
          b + ": ceil(0.25 / 0.1)");
    check(sys.reach({.initial_set = set_of(s), .t_final = 0.3},
                    alg::Standard{.time_step = 0.1, .taylor_terms = 6})
                  .time_interval.size() == 3,
          b + ": 0.3 / 0.1 stays 3");
    // a step longer than the horizon is refused: time_step is at most t_final
    check(test::raises(
              [&] {
                  (void)sys.reach({.initial_set = set_of(s), .t_final = 0.05},
                                  alg::Standard{.time_step = 0.1, .taylor_terms = 6});
              },
              Error::wrong_value),
          b + ": a step longer than t_final");
}

/// The verified float steps (linear_step = coralean) enclose the closed form without an input
/// set and are close to the proven sets with one; they take one system and one initial set, and a
/// step that some Taylor order admits.
void float_steps() {
    const LinearSys sys(Tensor({{-1.0, 0.5}, {-0.5, -1.0}}), Tensor({{1.0}, {0.0}}));
    const Zonotope X0(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    const Zonotope U(Tensor({0.2}), Tensor({{0.05}}));
    const alg::Standard exact{.time_step = 0.1, .taylor_terms = 8};
    alg::Standard verified = exact;
    verified.linear_step = alg::LinearStep::coralean;
    const Eigen::VectorXd d = (Eigen::VectorXd(2) << 0.3, -1.0).finished();
    for (const std::optional<Zonotope> &input : {std::optional<Zonotope>(), std::optional(U)}) {
        const ReachProblem<> problem{.initial_set = X0, .input_set = input, .t_final = 1};
        const ReachSet<> e = sys.reach(problem, exact), v = sys.reach(problem, verified);
        bool ok = v.time_interval.size() == 10 && v.time_point.size() == 11 && v.time_step == 0.1;
        for (std::size_t k = 0; ok && k < v.time_point.size(); ++k) {
            const double inner = support(e.time_point[k], d), outer = support(v.time_point[k], d);
            // with a varying input both over-approximate, neither contains the other
            ok = input ? std::abs(outer - inner) <= 1e-2
                       : outer >= inner - 1e-12 && outer <= inner + 1e-6;
        }
        check(ok, input ? "float steps: with an input set" : "float steps: without input");
    }
    // a batch of initial sets, and a step of 2500 s that no Taylor order admits
    const ReachProblem<> batch{.initial_set = Zonotope::stack({X0, X0}), .t_final = 1};
    check(test::raises([&] { (void)sys.reach(batch, verified); }, Error::not_supported),
          "float steps: a batch of initial sets");
    alg::Standard too_long = verified;
    too_long.time_step = 2500;
    too_long.taylor_terms = 2;
    check(test::raises([&] { (void)sys.reach({.initial_set = X0, .t_final = 3000}, too_long); },
                       Error::wrong_value),
          "float steps: a step no Taylor order admits");
}

/// Whether f raises Error::reach_set_explosion with the hint to the step size.
template <class F>
bool explodes(const F &f) {
    // "lower the time_step", or of the proven steps "shorten the time step"
    return test::raises(f, Error::reach_set_explosion, "time");
}

/// x' = a x from [0.9, 1.1] with a step of the size dt over ten steps: sets with NaN or infinity,
/// which reach returned as completed, are refused by every way to the sets.
template <class Alg>
void refused(const std::string &name, double a, const Alg &alg) {
    const LinearSys sys(Tensor({{a, 0.0}, {0.0, a}}));
    const Zonotope X0(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    const ReachProblem<> problem{.initial_set = X0, .t_final = 10 * alg.time_step};
    check(explodes([&] { (void)sys.reach(problem, alg); }), name + ", reach");
    check(explodes([&] { (void)sys.reach(problem, alg, [](const Zonotope &) {}); }),
          name + ", callback");
    check(explodes([&] {
              auto steps = alg.start(sys, problem);
              while (steps.next()) {
              }
          }),
          name + ", step by step");
}

/// Sets that are not finite: a state that overflows, and a step too large for the enclosure. A
/// smaller step or horizon, as the message says, gives finite sets.
void sets_that_are_not_finite_are_refused(const std::string &b) {
    using alg::LinearStep;
    const alg::Standard verified{.time_step = 1, .linear_step = LinearStep::coralean};
    refused(b + ": x' = -100 x, coralean", -100, verified);
    refused(b + ": x' = 800 x, coralean", 800,
            alg::Standard{.time_step = 0.1, .linear_step = LinearStep::coralean});
    // the same systems with a smaller step or horizon
    const Zonotope X0(Tensor({1.0}), Tensor({{0.1}}));
    const auto last = [&](double a, double t_final, const alg::Standard &standard) {
        return LinearSys(Tensor({{a}}))
            .reach({.initial_set = X0, .t_final = t_final}, standard)
            .time_interval.back()
            .interval()
            .sup()
            .item();
    };
    alg::Standard small = verified;
    small.time_step = 0.01;
    check(std::isfinite(last(-100, 10, small)), b + ": x' = -100 x, coralean, a smaller step");
    small.time_step = 0.001;
    check(std::isfinite(last(800, 0.5, small)), b + ": x' = 800 x, coralean, a smaller horizon");
    if (b == "lean") {
        return; // no matrix exponential
    }
    refused(b + ": x' = 800 x", 800, alg::Standard{.time_step = 0.1});
    refused(b + ": x' = -800 x", -800, alg::Standard{.time_step = 1});
    check(std::isfinite(last(-800, 1, {.time_step = 0.001})), b + ": x' = -800 x, a smaller step");
    check(std::isfinite(last(800, 0.5, {.time_step = 0.001})),
          b + ": x' = 800 x, a smaller horizon");
    // with an input set, and from a polynomial zonotope
    const LinearSys sys(Tensor({{800.0}}), Tensor({{1.0}}));
    check(explodes([&] {
              (void)sys.reach({.initial_set = X0, .input_set = X0, .t_final = 1},
                              alg::Standard{.time_step = 0.1});
          }),
          b + ": an input set");
    const ReachProblem<PolyZonotope> poly{.initial_set = PolyZonotope(X0), .t_final = 1};
    check(explodes([&] { (void)sys.reach(poly, alg::Standard{.time_step = 0.1}); }),
          b + ": a polynomial zonotope");
}

/// The same for the steps of an algorithm from e^{A dt}: a state that overflows, also with an input
/// set, and a step too large for the enclosure; a smaller horizon or step gives every set.
template <class Alg>
void refused_by_the_steps_of(const std::string &name, Alg alg) {
    alg.time_step = 0.1;
    refused(name + ": x' = 800 x", 800, alg);
    const LinearSys grows(Tensor({{800.0, 0.0}, {0.0, 800.0}}), Tensor({{1.0}, {0.0}}));
    ReachProblem<> problem{.initial_set = Zonotope(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}})),
                           .input_set = Zonotope(Tensor({0.1}), Tensor({{0.1}})),
                           .t_final = 1};
    check(explodes([&] { (void)grows.reach(problem, alg); }), name + ": an input set");
    problem.t_final = 0.5;
    check(grows.reach(problem, alg).time_interval.size() == 5, name + ": a smaller horizon");
    // the step
    alg.time_step = 1;
    refused(name + ": x' = -800 x", -800, alg);
    const LinearSys decays(Tensor({{-800.0, 0.0}, {0.0, -800.0}}), Tensor({{1.0}, {0.0}}));
    alg.time_step = 0.1;
    check(decays.reach(problem, alg).time_interval.size() == 5, name + ": a smaller step");
}

/// Every other algorithm that steps with e^{A dt}, on zonotopes and polynomial zonotopes.
void refused_by_the_other_algorithms(const std::string &b) {
    refused_by_the_steps_of(b + ", wrapping_free", alg::WrappingFree{});
    refused_by_the_steps_of(b + ", from_start", alg::FromStart{});
    refused_by_the_steps_of(b + ", decomposition",
                            alg::Decomposition{.partition = {{0, 0}, {1, 1}}});
    const LinearSys sys(Tensor({{800.0}}));
    const PolyZonotope X0(Zonotope(Tensor({1.0}), Tensor({{0.1}})));
    check(explodes([&] {
              (void)sys.reach(ReachProblem<PolyZonotope>{.initial_set = X0, .t_final = 1},
                              alg::WrappingFree{.time_step = 0.1});
          }),
          b + ", wrapping_free: a polynomial zonotope");
}

/// Large finite entries pass although their sum overflows; one that is not finite does not.
void only_the_entries_decide(const std::string &b) {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Tensor large({1.5e308, 1.5e308}), none = Tensor::zeros({0, 2});
    check(priv_entries_finite(std::vector<Tensor>{large, none, Tensor()}), b + ": large entries");
    for (const Tensor &bad : {Tensor({1.0, inf}), Tensor({-inf, inf}), Tensor({nan, 1.0})}) {
        check(!priv_entries_finite(std::vector<Tensor>{none, large, bad}),
              b + ": an entry that is not finite");
    }
}

/// t_final 0 and time_step 0 are refused; with the checks off the sets are the same.
void checks_and_their_switch() {
    const LinearSys sys = LinearSys(Tensor({{-1.0, 0.5}, {-0.5, -1.0}}));
    const Zonotope X0 = Zonotope(Tensor({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}}));
    check(
        test::raises(
            [&] { sys.reach({.initial_set = X0, .t_final = 0}, alg::Standard{.time_step = 0.1}); },
            Error::wrong_value),
        "reach: t_final 0");
    check(test::raises(
              [&] { sys.reach({.initial_set = X0, .t_final = 1}, alg::Standard{.time_step = 0}); },
              Error::wrong_value),
          "reach: time_step 0");
    const ReachProblem<> problem{.initial_set = X0, .t_final = 1};
    const Tensor on =
        (sys.reach(problem, alg::Standard{.time_step = 0.1}).time_point.back()).center();
    ChecksScope off(false);
    // the checks off give the same result
    check(test::close(
              (sys.reach(problem, alg::Standard{.time_step = 0.1}).time_point.back()).center(), on,
              0),
          "reach: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        time_points_are_exact(b);
        a_zero_system_stays_put(b);
        counts_steps_up(b);
        sets_that_are_not_finite_are_refused(b);
        refused_by_the_other_algorithms(b);
        only_the_entries_decide(b);
    });
    {
        const BackendScope lean("lean");
        sets_that_are_not_finite_are_refused("lean");
        only_the_entries_decide("lean");
    }
    {
        // a backend whose tensors are not read as memory of the CPU, as on a GPU
        test::register_toy_backend("toy");
        const BackendScope toy("toy");
        only_the_entries_decide("toy");
    }
    float_steps();
    checks_and_their_switch();
    return test::finish("linear_sys reach (steps)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

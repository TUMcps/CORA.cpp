// test_linear_sys_reach_steps - linear_sys reach: the time points are exact, the number of steps,
//
// a system that does not move, and the refusal
// of sets that are not finite

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/reach.m
// PROPERTY: contDynamics/@linearSys/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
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

/// Whether f raises Error::reach_set_explosion with the hint to the step size.
template <class F>
bool explodes(const F &f) {
    // "lower the time_step", or of the proven steps "take a smaller time_step"
    return test::raises(f, Error::reach_set_explosion, "time_step");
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
    const Zonotope X0(Tensor({1.0}), Tensor({{0.1}}));
    const auto last = [&](double a, double t_final, const alg::Standard &standard) {
        return LinearSys(Tensor({{a}}))
            .reach({.initial_set = X0, .t_final = t_final}, standard)
            .time_interval.back()
            .interval()
            .sup()
            .item();
    };
    if (b == "lean") {
        return; // no matrix exponential
    }
    // ||A|| time_step above 2^16: no substeps reach it
    refused(b + ": x' = 1e6 x", 1e6, alg::Standard{.time_step = 0.1});
    refused(b + ": x' = -1e5 x", -1e5, alg::Standard{.time_step = 1});
    // below, substeps enclose e^{A time_step} (80 and 800), and only a state that overflows raises
    check(std::isfinite(last(-800, 1, {.time_step = 0.1})), b + ": x' = -800 x, substeps");
    check(test::raises([&] { (void)last(800, 1, {.time_step = 0.1}); }, Error::reach_set_explosion,
                       "t_final"),
          b + ": x' = 800 x, a state that overflows");
    check(std::isfinite(last(-800, 1, {.time_step = 0.001})), b + ": x' = -800 x, a smaller step");
    check(std::isfinite(last(800, 0.5, {.time_step = 0.001})),
          b + ": x' = 800 x, a smaller horizon");
    // with an input set, and from a polynomial zonotope
    const LinearSys sys(Tensor({{800.0}}), Tensor({{1.0}}));
    check(test::raises(
              [&] {
                  (void)sys.reach({.initial_set = X0, .input_set = X0, .t_final = 1},
                                  alg::Standard{.time_step = 0.1});
              },
              Error::reach_set_explosion, "t_final"),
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
    checks_and_their_switch();
    return test::finish("linear_sys reach (steps)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

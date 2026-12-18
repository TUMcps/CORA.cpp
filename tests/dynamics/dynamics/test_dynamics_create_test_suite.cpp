// test_dynamics_create_test_suite - random test suites of discrete-time systems
//
// A suite drawn from the true sets of a linear system conforms to them (isconform, closed form and
// brute force), and no longer when U shrinks; the shapes, the seed and the state set; each input
// curve with pinned parameters is zero but on its window, clamped, and of its formula; a nonlinear
// system gives a suite too; wrong calls are refused.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: contDynamics/@contDynamics/createTestSuite.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/test_suite.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_brute_force.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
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

/// A system with an input and an offset.
LinearSysDT aux_system() {
    return LinearSysDT(Tensor({{0.9, 0.1}, {-0.1, 0.9}}), Tensor({{0.0}, {0.1}}),
                       test::vec({0.01, 0.0}), Tensor({{1.0, 0.0}}), Tensor({{0.2}}),
                       test::vec({0.5}), std::nullopt, std::nullopt, 0.1);
}

/// The true sets R0 and U.
ReachProblem<> aux_sets() {
    ReachProblem<> P;
    P.initial_set = Zonotope(test::vec({0.0, 0.0}), Tensor({{0.05, 0.0}, {0.0, 0.05}}));
    P.input_set = Zonotope(test::vec({0.0}), Tensor({{0.2}}));
    return P;
}

/// The pinned parameters (u_min, u_max, c, s, A1, A2) of the curves.
Interval aux_pinned() {
    const std::vector<double> p = {-1.0, 1.0, 0.5, 0.5, 0.8, 2.0};
    return Interval(test::vec(p), test::vec(p));
}

/// A suite of the true sets conforms to them, a smaller U does not.
void own_suite_conforms(const std::string &b) {
    Rng rng(3);
    const Trajectory suite =
        create_test_suite(aux_system(), aux_sets(), 8, 4, 5, TestSuiteOptions{.p_extr = 0.5}, rng);
    check(suite.y()->shape() == std::vector<int64_t>{4, 5, 8, 1} &&
              suite.u()->shape() == std::vector<int64_t>{4, 8, 1},
          b + ": the shapes");
    check(aux_system().isconform(suite, aux_sets(), 1e-9).conform, b + ": conform (dyn)");
    check(aux_system().isconform(suite, aux_sets(), alg::IsconformBruteForce{}, 1e-9).conform,
          b + ": conform (brute force)");
    // with half of U the extreme inputs leave the sets
    ReachProblem<> half = aux_sets();
    half.input_set = Zonotope(test::vec({0.0}), Tensor({{0.1}}));
    check(!aux_system().isconform(suite, half, 1e-9).conform, b + ": a smaller U does not");
    // the same seed repeats, the nominal states come from the state set
    Rng again(3);
    check(test::close(*create_test_suite(aux_system(), aux_sets(), 8, 4, 5,
                                         TestSuiteOptions{.p_extr = 0.5}, again)
                           .y(),
                      *suite.y(), 0.0),
          b + ": the same seed repeats");
    const Interval box(test::vec({1.0, 2.0}), test::vec({1.5, 3.0}));
    const Trajectory s = create_test_suite(aux_system(), aux_sets(), 4, 6, 1,
                                           TestSuiteOptions{.state_set = Set(box)}, rng);
    check(box.contains(s.x()->reshape(Shape{6, 2})).all(), b + ": the nominal states in the set");
}

/// The curves with pinned parameters: a window of round(0.5 * 10) = 5 steps from step 3.
void the_curves(const std::string &b) {
    Rng rng(4);
    const auto nominal = [&](const std::string &type) {
        TestSuiteOptions o{.input_curve = {type}, .curve_set = aux_pinned()};
        return create_test_suite(aux_system(), aux_sets(), 10, 1, 1, o, rng).u()->data();
    };
    // the start round(0.5 * 6) = 3: steps 3 to 7 (1-based) of the window
    const std::vector<double> sine = nominal("sin_wave");
    bool ok = true;
    for (std::size_t k = 0; k < 10; ++k) {
        const double t = double(k) - 2;
        const double want =
            (k >= 2 && k < 7)
                ? std::clamp(0.8 * std::sin(2.0 * (2 * std::numbers::pi / 5) * t), -1.0, 1.0)
                : 0.0;
        ok = ok && std::abs(sine[k] - want) < 1e-12;
    }
    check(ok, b + ": sin_wave is A1 sin(2 pi A2 (t - 1) / w) on its window");
    // the sigmoid starts at zero, every curve is clamped to [u_min, u_max]
    const std::vector<double> sigmoid = nominal("sigmoid");
    check(sigmoid[2] == 0 && sigmoid[0] == 0 && sigmoid[6] > 0, b + ": sigmoid from zero");
    for (const std::string type : {"rand", "randn", "bezier", "sigmoid", "sin_wave"}) {
        const std::vector<double> u = nominal(type);
        bool inside = u[0] == 0 && u[1] == 0 && u[7] == 0;
        for (const double v : u) {
            inside = inside && v >= -1 && v <= 1;
        }
        check(inside, b + ": " + type + " is zero off its window and clamped");
    }
    // the Bezier curve ends at zero and passes near A1 and A2
    const std::vector<double> bezier = nominal("bezier");
    check(std::abs(bezier[2]) < 1e-12 && std::abs(bezier[6]) < 1e-12 && bezier[4] > 0.5,
          b + ": bezier from 0 to 0 through its control points");
}

/// A nonlinear system, and the refusals.
void nonlinear_and_refusals() {
    const NonlinearSysDT sys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] + 0.1 * x[1], x[1] + 0.1 * (-sin(x[0]) + u[0])};
        },
        2, 1, 0.1,
        [](const std::vector<Expr> &x, const std::vector<Expr> &) {
            return std::vector<Expr>{x[0]};
        },
        1);
    // a suite of the nonlinear system, and one of the defaults
    Rng rng(5);
    check(create_test_suite(sys, aux_sets(), 6, 2, 3, TestSuiteOptions{}, rng).y()->shape() ==
              std::vector<int64_t>{2, 3, 6, 1},
          "a nonlinear system");
    check(create_test_suite(aux_system(), aux_sets(), 3, 1, 1).num_trajectories() == 1,
          "the defaults");
    // the options and the sizes that are refused
    check(test::raises(
              [&] {
                  create_test_suite(aux_system(), aux_sets(), 5, 1, 1,
                                    TestSuiteOptions{.input_curve = {"square"}}, rng);
              },
              Error::wrong_value),
          "an unknown curve is refused");
    check(test::raises(
              [&] {
                  create_test_suite(aux_system(), aux_sets(), 5, 1, 1,
                                    TestSuiteOptions{.p_extr = 2.0}, rng);
              },
              Error::wrong_value),
          "p_extr above 1 is refused");
    check(test::raises([&] { create_test_suite(aux_system(), aux_sets(), 1, 1, 1); },
                       Error::wrong_value),
          "one time point is refused");
    // with the checks off a valid call still draws its suite
    ChecksScope off(false);
    check(create_test_suite(aux_system(), aux_sets(), 4, 2, 2).num_trajectories() == 2,
          "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        own_suite_conforms(b);
        the_curves(b);
    });
    nonlinear_and_refusals();
    return test::finish("create_test_suite");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

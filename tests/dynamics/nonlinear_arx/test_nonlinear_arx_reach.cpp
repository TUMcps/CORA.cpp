// test_nonlinear_arx_reach - nonlinearARX reach: enclosure of runs and of the exact linear sets
//
// Random runs of CORA's example from the initial window under inputs from U (extreme points, fixed
// seed) lie in the output sets; with a linear equation the sets hold the exact ones of the linear
// ARX model; wrong problems are refused, and the checks off do not change the sets.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/reach.m
// PROPERTY: contDynamics/@nonlinearARX/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "dynamics/linear_arx/arx_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The problem of CORA's example: a box around the MATLAB window, a small input set.
ReachProblem<> aux_problem() {
    return {.initial_set =
                Zonotope(test::arx::nonlinear_y0().reshape(Shape{6}), Tensor::eye(6) * 0.05),
            .input_set = Zonotope(test::vec({0.0, 0.05}), Tensor::eye(2) * 0.02),
            .t_final = 1.25,
            .input = test::arx::nonlinear_inputs()};
}

/// Reach encloses runs.
void reach_encloses_runs(const std::string &b) {
    const NonlinearARX sys = test::arx::nonlinear();
    const ReachProblem<> problem = aux_problem();
    const ReachSet<> R = sys.reach(problem, alg::DiscreteLinearization{});
    Rng rng(8);
    const int64_t M = 100;
    const Tensor y0 = problem.initial_set->rand_point(M, "extreme", rng).reshape(Shape{M, 2, 3});
    const Tensor u = problem.input_set->rand_point(M * 6, "extreme", rng).reshape(Shape{M, 6, 2}) +
                     test::arx::nonlinear_inputs().expand_dims(0);
    const Tensor y = sys.simulate(y0, 1.25, u).y()->squeeze(1);
    bool inside = R.time_point.size() == 6;
    for (int64_t k = 0; k < 6 && inside; ++k) {
        inside = R.time_point[std::size_t(k)]
                     .contains(y.slice(1, k, k + 1).squeeze(1), "exact", 1e-9)
                     .all();
    }
    check(inside, b + ": the runs lie in the sets");
}

/// The sets hold the exact linear ones.
void holds_the_exact_linear_sets(const std::string &b) {
    const ReachProblem<> linear{.initial_set =
                                    Zonotope(test::vec({1, 2, -1, 0.5}), Tensor::eye(4) * 0.1),
                                .input_set = Zonotope(test::vec({0.05}), Tensor({{0.1}})),
                                .t_final = 0.9};
    const ReachSet<> Rn =
        test::arx::linear_as_nonlinear().reach(linear, alg::DiscreteLinearization{});
    const ReachSet<> Rl = test::arx::linear().reach(linear);
    bool holds = true;
    for (std::size_t k = 0; k < 10; ++k) {
        holds = holds && Rn.time_point[k].contains(Rl.time_point[k], "exact", 1e-9);
    }
    check(holds, b + ": the exact sets of the linear model");
}

/// Wrong problems are refused.
void wrong_problems_are_refused(const std::string &b) {
    const NonlinearARX sys = test::arx::nonlinear();
    const Zonotope point(test::vec({1, 2, 3}), Tensor::zeros({0, 3}));
    check(
        test::raises(
            [&] { sys.reach({.initial_set = point, .t_final = 1}, alg::DiscreteLinearization{}); },
            Error::dimension_mismatch),
        b + ": the initial set is the window");
    const Tensor on =
        sys.reach(aux_problem(), alg::DiscreteLinearization{}).time_point.back().generators();
    ChecksScope off(false);
    const Tensor G =
        sys.reach(aux_problem(), alg::DiscreteLinearization{}).time_point.back().generators();
    check(test::close(G, on, 0), b + ": the checks off");
}

/// Outputs that overflow, which were returned with infinite entries, are refused; the ones before
/// are those of the hand computation, bit for bit.
void outputs_that_overflow_are_refused(const std::string &b) {
    const double a = std::ldexp(1.0, 500);
    // y(k) = 2^500 y(k-1) + u(k), and y(k) = y(k-1)^2
    const NonlinearARX linear(
        [&](const auto &y, const auto &u) { return std::vector{a * y[1] + u[1]}; }, 1, 1, 2, 0.1);
    const NonlinearARX square([](const auto &y, const auto &) { return std::vector{y[1] * y[1]}; },
                              1, 1, 2, 0.1);
    const Zonotope U(test::vec({0.0}), Tensor({{0.125}}));
    const auto reach = [&](const NonlinearARX &sys, double start, double t_final) {
        return sys.reach(
            {.initial_set = Zonotope(test::vec({start, start}), Tensor::eye(2) * 0.125),
             .input_set = U,
             .t_final = t_final},
            alg::DiscreteLinearization{});
    };
    // the last finite output, then the first that overflows
    const ReachSet<> R = reach(linear, 1, 0.3);
    check(R.time_point.size() == 4 && test::close(R.time_point[2].center(), {a}, 0) &&
              test::close(R.time_point[3].center(), {a * a}, 0),
          b + ": finite");
    check(test::raises([&] { (void)reach(linear, 1, 0.4); }, Error::reach_set_explosion,
                       "lower t_final"),
          b + ": 2^500 y(k-1)");
    check(reach(square, 10, 0.9).time_point.size() == 10, b + ": y(k-1)^2, finite");
    check(test::raises([&] { (void)reach(square, 10, 1.0); }, Error::reach_set_explosion),
          b + ": y(k-1)^2");
}

/// Reach refuses an input set of another dimension and a horizon shorter than the window; each
/// message names reach.
void refusals() {
    const NonlinearARX sys = test::arx::nonlinear();
    const Zonotope Y0(Tensor::zeros({6}), Tensor::zeros({0, 6}));
    const Zonotope three(Tensor::zeros({3}), Tensor::eye(3));
    const alg::DiscreteLinearization alg{};
    test::refuses_all({
        {"U of three inputs",
         [&] { sys.reach({.initial_set = Y0, .input_set = three, .t_final = 1.0}, alg); },
         Error::dimension_mismatch, "NonlinearARX.reach"},
        {"a horizon of one point", [&] { sys.reach({.initial_set = Y0, .t_final = 0.0}, alg); },
         Error::wrong_value, "NonlinearARX.reach"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        outputs_that_overflow_are_refused(b);
        reach_encloses_runs(b);
        holds_the_exact_linear_sets(b);
        wrong_problems_are_refused(b);
    });
    refusals();
    return test::finish("nonlinearARX reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

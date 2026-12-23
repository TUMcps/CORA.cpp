// test_linear_sys_reach_inner - the algorithm "inner" of reach: an inner approximation
//
// CORA's stored set of its unit test, points that run backward into the initial set, an input
// that CORA's outer approximation encloses, and the reduction from inside.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/reachInner.m
// PROPERTY: contDynamics/@linearSys/reachInner.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The five-dimensional system of CORA's unit test, B the identity.
Tensor five_dim_A() {
    return Tensor({{-1, -4, 0, 0, 0},
                   {4, -1, 0, 0, 0},
                   {0, 0, -3, 1, 0},
                   {0, 0, -1, -3, 0},
                   {0, 0, 0, 0, -2}});
}

/// The initial set of CORA's unit test: center 1, generators 0.1 I.
Zonotope five_dim_X0() { return {Tensor::ones({5}), Tensor::eye(5) * 0.1}; }

/// CORA's stored interval enclosure of the set at t = 1 (test_linearSys_reachInner).
void the_set_matches_the_stored_one(const std::string &b) {
    const LinearSys sys(five_dim_A(), Tensor::eye(5));
    const ReachProblem<> problem{.initial_set = five_dim_X0(), .t_final = 1.0};
    const ReachSet<> R = sys.reach(problem, alg::Inner{.time_step = 0.02, .zonotope_order = 20});
    check(R.time_point.size() == 51 && R.time_interval.empty(), b + ": 51 time points only");
    const Interval I = R.time_point.back().interval();
    const Tensor lo({-0.013937383819512, -0.570761541921580, 0.061914997162599, -0.021873749737811,
                     0.121801754912951});
    const Tensor hi({0.089837441984412, -0.466986716117656, 0.075673885420954, -0.008114861479455,
                     0.148868811560274});
    check(test::close(I.inf(), lo, 1e-12) && test::close(I.sup(), hi, 1e-12),
          b + ": the stored set");
}

/// Every point of the set at t runs backward into the initial set: without an input, x = e^{A t}
/// x0.
void points_run_backward_into_the_initial_set(const std::string &b) {
    const LinearSys sys(five_dim_A(), Tensor::eye(5));
    const Zonotope X0 = five_dim_X0();
    const ReachProblem<> problem{.initial_set = X0, .t_final = 1.0};
    cora::Rng rng(3);
    // order 1 and "yang": the reduction acts from step to step, the set stays inside
    const ReachSet<> R = sys.reach(
        problem, alg::Inner{.time_step = 0.1, .zonotope_order = 1, .reduction_technique = "yang"});
    const Tensor back = (five_dim_A() * -1.0).expm();
    for (const Tensor &x : {R.time_point.back().rand_point(20, "extreme", rng),
                            R.time_point.back().rand_point(20, "standard", rng)}) {
        for (int64_t i = 0; i < x.size(0); ++i) {
            const Tensor p =
                back.matmul(x.slice(0, i, i + 1).reshape(Shape{5, 1})).reshape(Shape{5});
            check(X0.contains(p, "exact", 1e-4).all(), b + ": the backward point is in X0");
        }
    }
}

/// With an input set, the inner approximation lies in the outer approximation of the same step.
void the_inner_set_lies_in_the_outer_one(const std::string &b) {
    const Tensor A({{-1, -4}, {4, -1}});
    const Tensor B({{1.0}, {0.5}});
    const LinearSys sys(A, B);
    const Zonotope U(Tensor({0.5}), Tensor({{0.2}}));
    const ReachProblem<> problem{.initial_set = Zonotope(Tensor({1.0, 1.0}), Tensor::eye(2) * 0.1),
                                 .input_set = U,
                                 .t_final = 1.0};
    const ReachSet<> in = sys.reach(problem, alg::Inner{.time_step = 0.01, .zonotope_order = 20});
    const ReachSet<> out = sys.reach(
        problem, alg::Standard{.time_step = 0.01, .taylor_terms = 5, .zonotope_order = 20});
    cora::Rng rng(5);
    for (std::size_t k = 0; k < in.time_point.size(); k += 10) {
        const Tensor x = in.time_point[k].rand_point(10, "extreme", rng);
        for (int64_t i = 0; i < x.size(0); ++i) {
            check(out.time_point[k]
                      .contains(x.slice(0, i, i + 1).reshape(Shape{2}), "exact", 1e-9)
                      .all(),
                  b + ": inner point " + std::to_string(i) + " in the outer set of step " +
                      std::to_string(k));
        }
    }
}

/// The input is added as T B U: a point input moves the center of the first step by T B u.
void the_input_is_added_in_every_step(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0}}), Tensor({{1.0}}));
    const ReachProblem<> problem{.initial_set = Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})),
                                 .input_set = Zonotope(Tensor({1.0}), Tensor::zeros({0, 1})),
                                 .t_final = 5.0};
    const ReachSet<> R = sys.reach(problem, alg::Inner{.time_step = 0.5});
    // x' = -x + 1 from 0: x(5) = 1 - e^-5, reached with the constant input 1
    check(test::close(R.time_point.back().center(), Tensor({1.0 - std::exp(-5.0)}), 1e-12),
          b + ": the state at 5");
}

/// The outputs are those of C, the checks refuse a horizon below one step.
void outputs_and_checks(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0, 0.0}, {0.0, -2.0}}), Tensor::eye(2), Tensor({{1.0, 1.0}}));
    const Zonotope X0(Tensor({1.0, 2.0}), Tensor::eye(2) * 0.1);
    const ReachSet<> R =
        sys.reach({.initial_set = X0, .t_final = 1.0}, alg::Inner{.time_step = 0.5});
    check(R.time_point.front().dim() == 1, b + ": one output");
    check(test::raises(
              [&] { sys.reach({.initial_set = X0, .t_final = 0.1}, alg::Inner{.time_step = 0.5}); },
              Error::wrong_value),
          b + ": a horizon below a step");
    check(test::raises(
              [&] { sys.reach({.initial_set = X0, .t_final = 1.2}, alg::Inner{.time_step = 0.5}); },
              Error::wrong_value),
          b + ": a horizon that is no multiple of the step");
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = X0, .t_final = 1.0},
                            alg::Inner{.time_step = 0.5, .reduction_technique = "boxLP"});
              },
              Error::wrong_value),
          b + ": a technique that is not offered");
}

/// A state that overflows is refused, also with an input set: reach returned such sets as
/// completed. A smaller horizon gives every set, and a large decay in one step is no reason to
/// refuse.
void sets_that_are_not_finite_are_refused(const std::string &b) {
    const LinearSys sys(Tensor({{800.0, 0.0}, {0.0, 800.0}}), Tensor::eye(2));
    const Zonotope X0(Tensor({1.0, 1.0}), Tensor::eye(2) * 0.1);
    const alg::Inner alg{.time_step = 0.1};
    ReachProblem<> problem{.initial_set = X0, .t_final = 1.0};
    const auto refused = [&] {
        return test::raises([&] { (void)sys.reach(problem, alg); }, Error::reach_set_explosion,
                            "lower the time_step or t_final");
    };
    check(refused(), b + ": a state that overflows");
    problem.input_set = X0;
    check(refused(), b + ": a state that overflows, with an input set");
    problem.t_final = 0.5;
    check(sys.reach(problem, alg).time_point.size() == 6, b + ": a smaller horizon");
    const LinearSys decays(Tensor::eye(2) * -800.0);
    const ReachSet<> R =
        decays.reach({.initial_set = X0, .t_final = 5.0}, alg::Inner{.time_step = 1});
    check(R.time_point.size() == 6, b + ": a large decay in a step");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_set_matches_the_stored_one(b);
        points_run_backward_into_the_initial_set(b);
        the_inner_set_lies_in_the_outer_one(b);
        the_input_is_added_in_every_step(b);
        outputs_and_checks(b);
        sets_that_are_not_finite_are_refused(b);
    });
    return test::finish("linear_sys reach inner");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

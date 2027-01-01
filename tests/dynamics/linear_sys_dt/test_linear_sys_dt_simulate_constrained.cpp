// test_linear_sys_dt_simulate_constrained - linearSysDT simulate_constrained: runs stay in the sets
//
// Random runs (fixed seeds) of a system with disturbance and noise from boxes: every state after
// the first lies in its target and every input in U, the outputs are those of the states. A
// target out of reach, a system without B and sets of the wrong dimension are refused.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       17-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/simulateConstrained.m
// PROPERTY: contDynamics/@linearSysDT/simulateConstrained.m
// CORA: contDynamics/@contDynamics/private/priv_simulateConstrainedRandom.m
// PROPERTY: contDynamics/@contDynamics/private/priv_simulateConstrainedRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The system x+ = A x + u + c + w, y = x1 + 0.1 u1 + 0.2 v.
LinearSysDT aux_system() {
    return {Tensor::from_data({1.0, 0.1, 0.0, 1.0}, {2, 2}),
            Tensor::eye(2),
            Tensor::from_data({0.05, 0.0}, {2}),
            Tensor::from_data({1.0, 0.0}, {1, 2}),
            Tensor::from_data({0.1, 0.0}, {1, 2}),
            std::nullopt,
            Tensor::eye(2),
            Tensor::from_data({0.2}, {1, 1}),
            0.1};
}

/// A box (center, radius) as a zonotope of dimension 2.
Zonotope aux_box(double c1, double c2, double r) {
    return {Tensor::from_data({c1, c2}, {2}), Tensor::from_data({r, 0.0, 0.0, r}, {2, 2})};
}

/// Every state after the first in its target, every input in U, and the outputs of the states.
void runs_stay_in_the_targets() {
    const LinearSysDT sys = aux_system();
    const Zonotope U = aux_box(0.0, 0.0, 1.0), W = aux_box(0.0, 0.0, 0.05);
    const Zonotope V(Tensor::from_data({0.0}, {1}), Tensor::from_data({1.0}, {1, 1}));
    const std::vector<Zonotope> targets = {aux_box(0.5, 0.0, 0.3), aux_box(0.2, 0.3, 0.3),
                                           aux_box(0.0, 0.0, 0.2), aux_box(0.0, 0.0, 0.2)};
    // five runs from random initial states
    Rng rng(3);
    for (int trial = 0; trial < 5; ++trial) {
        const Tensor x0 = aux_box(0.1, -0.1, 0.2).rand_point(1, rng).reshape({2});
        const Trajectory T = sys.simulate_constrained(x0, targets, U, W, V, rng);
        const Tensor x = T.x()->reshape({5, 2}), u = T.u()->reshape({5, 2});
        const Tensor y = T.y()->reshape({5});
        // the states in their targets, the inputs in U
        for (int64_t k = 0; k < 4; ++k) {
            const Tensor xk = x.slice(0, k + 1, k + 2).reshape({2});
            check(targets[std::size_t(k)].contains(xk, "exact", 1e-9).all(),
                  "the state of step " + std::to_string(k + 1) + " in its target");
        }
        check(U.contains(u, "exact", 1e-9).all(), "every input in U");
        // the outputs: x1 + 0.1 u1 + 0.2 v with v in [-1, 1]
        const Tensor nominal = x.slice(1, 0, 1).reshape({5}) + u.slice(1, 0, 1).reshape({5}) * 0.1;
        check((y - nominal).abs().max().item() <= 0.2 + 1e-12, "the outputs of the states");
    }
}

/// simulate_random "constrained": several runs, each in the targets, from points of R0.
void random_runs_stay_in_the_targets() {
    const LinearSysDT sys = aux_system();
    ReachProblem<> problem{.initial_set = aux_box(0.1, -0.1, 0.2),
                           .input_set = aux_box(0.0, 0.0, 1.0)};
    const std::vector<Zonotope> targets = {aux_box(0.5, 0.0, 0.3), aux_box(0.2, 0.3, 0.3)};
    Rng rng(5);
    const Trajectory T = sys.simulate_random(problem, targets, 5, rng);
    const Tensor x = *T.x();
    check(x.size(0) == 5 && x.size(2) == 3, "five runs of three states");
    for (int64_t m = 0; m < 5; ++m) {
        for (int64_t k = 0; k <= 2; ++k) {
            const Tensor p = x.slice(0, m, m + 1).slice(2, k, k + 1).reshape({2});
            const Zonotope &set = k == 0 ? *problem.initial_set : targets[std::size_t(k - 1)];
            check(set.contains(p, "exact", 1e-9).all(), "the state in its set");
        }
    }
    check(test::raises([&] { (void)sys.simulate_random(problem, targets, 0, rng); },
                       Error::wrong_value),
          "no samples");
    check(test::raises([&] { (void)sys.simulate_random({}, targets, 2, rng); }, Error::wrong_value),
          "no sets");
}

/// A target out of reach, no B and sets of the wrong dimension are refused.
void refusals() {
    const LinearSysDT sys = aux_system();
    const Zonotope U = aux_box(0.0, 0.0, 1.0);
    const Tensor x0 = Tensor::from_data({0.0, 0.0}, {2});
    Rng rng(1);
    // a target no input of U reaches
    check(test::raises(
              [&] {
                  (void)sys.simulate_constrained(x0, {aux_box(100.0, 0.0, 0.1)}, U, std::nullopt,
                                                 std::nullopt, rng);
              },
              Error::special_error),
          "a target out of reach");
    // a system without inputs, and an input set of the wrong dimension
    const LinearSysDT no_input(Tensor::eye(2), 0.1);
    check(test::raises(
              [&] {
                  (void)no_input.simulate_constrained(x0, {aux_box(0.0, 0.0, 1.0)}, U, std::nullopt,
                                                      std::nullopt, rng);
              },
              Error::wrong_value),
          "no B");
    const Zonotope U1(Tensor::from_data({0.0}, {1}), Tensor::from_data({1.0}, {1, 1}));
    check(test::raises(
              [&] {
                  (void)sys.simulate_constrained(x0, {aux_box(0.0, 0.0, 1.0)}, U1, std::nullopt,
                                                 std::nullopt, rng);
              },
              Error::dimension_mismatch),
          "U of the wrong dimension");
    // the same run with the checks off
    Rng a(2), b(2);
    const Trajectory on =
        sys.simulate_constrained(x0, {aux_box(0.0, 0.0, 1.0)}, U, std::nullopt, std::nullopt, a);
    ChecksScope off(false);
    const Trajectory T =
        sys.simulate_constrained(x0, {aux_box(0.0, 0.0, 1.0)}, U, std::nullopt, std::nullopt, b);
    check(test::close(*T.x(), *on.x(), 0.0), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    runs_stay_in_the_targets();
    random_runs_stay_in_the_targets();
    refusals();
    return test::finish("linearSysDT simulate_constrained");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

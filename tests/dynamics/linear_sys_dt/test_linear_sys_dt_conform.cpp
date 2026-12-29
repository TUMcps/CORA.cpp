// test_linear_sys_dt_conform - conform and isconform of linearSysDT: properties and MATLAB CORA
//
// Test suites simulated from known sets (fixed seeds): the synthesized sets hold every measurement
// (by isconform and by reach of each test case), shrinking them by one percent loses one, a
// perturbed measurement is found, both encodings of the containment reach the same cost, a second
// call gives the same result; the cost of CORA's pedestrian benchmark agrees with MATLAB CORA.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/conform.m
// CORA: contDynamics/@contDynamics/isconform.m
// CORA: contDynamics/@linearSysDT/isconform_dyn.m
// PROPERTY: contDynamics/@contDynamics/conform.m
// PROPERTY: contDynamics/@contDynamics/isconform.m
// PROPERTY: contDynamics/@linearSysDT/isconform_dyn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/conform_testing.h"
#include "dynamics/linear_sys_dt/matlab_reference_conform.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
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

/// A test suite of M test cases with S realizations of K points, from random points of R0 and U.
Trajectory aux_suite(const LinearSysDT &sys, const Zonotope &R0, const Zonotope &U, int64_t M,
                     int64_t S, int64_t K, Rng &rng) {
    const int64_t m = sys.input_dim();
    const Tensor u = Zonotope(R0.center().zeros_like(Shape{m}), Tensor::eye(m))
                         .rand_point(M * K, rng)
                         .reshape(Shape{M, K, m});
    const Tensor x0 =
        Zonotope(R0.center().zeros_like(Shape{sys.dim()}), Tensor::eye(sys.dim()) * 0.1)
            .rand_point(M, rng);
    std::vector<Tensor> ys;
    for (int64_t s = 0; s < S; ++s) {
        const Tensor xs = x0 + R0.rand_point(M, rng);
        const Tensor us = u + U.rand_point(M * K, rng).reshape(Shape{M, K, m});
        ys.push_back(sys.simulate(xs, double(K - 1) * sys.time_step(), us).y()->squeeze(1));
    }
    return Trajectory(u, x0.reshape(Shape{M, 1, 1, sys.dim()}), Tensor::stack(ys, 1), {},
                      sys.time_step());
}

/// The sets hold the data.
void the_sets_hold_the_data(const std::string &b) {
    const LinearSysDT sys = test::conform::pedestrian();
    Rng rng(3);
    const Zonotope R0(Tensor::zeros({4}), Tensor::eye(4) * 0.01);
    const Zonotope U(test::vec({0.1, 0.1, -0.05, -0.05}), Tensor::eye(4) * 0.2);
    const Trajectory suite = aux_suite(sys, R0, U, 2, 3, 4, rng);
    const ReachProblem<> estimate = test::conform::estimate(4, 4);
    double costs[2];
    int i = 0;
    for (const std::string constraints : {"gen", "half"}) {
        const std::string what = b + " " + constraints;
        const ConformResult r =
            sys.conform(suite, estimate, alg::ConformWhite{.constraints = constraints});
        check(r.feasible, what + ": feasible");
        costs[i++] = r.cost.item();
        check(sys.isconform(suite, r.sets, 1e-7).conform, what + ": isconform on the sets");
        // reach of every test case from its initial state holds its measurements
        for (int64_t m = 0; m < 2; ++m) {
            ReachProblem<> P = r.sets;
            P.initial_set =
                *r.sets.initial_set + suite.initial_state().slice(0, m, m + 1).squeeze(0);
            P.input = suite.u()->slice(0, m, m + 1).squeeze(0);
            P.t_final = 3 * sys.time_step();
            const ReachSet<> Y =
                sys.output_set(sys.reach(P, alg::DiscreteStandard{.zonotope_order = 1000}), P);
            for (int64_t k = 0; k < 4; ++k) {
                check(Y.time_point[std::size_t(k)]
                          .contains(
                              suite.y()->slice(0, m, m + 1).slice(2, k, k + 1).reshape(Shape{3, 2}),
                              "exact", 1e-7)
                          .all(),
                      what + ": reach of test case " + std::to_string(m));
            }
        }
        // shrunk by one percent, some measurement is outside: the cost is least
        ReachProblem<> small = r.sets;
        small.initial_set =
            Zonotope(r.sets.initial_set->center(), r.sets.initial_set->generators() * 0.99);
        small.input_set =
            Zonotope(r.sets.input_set->center(), r.sets.input_set->generators() * 0.99);
        check(!sys.isconform(suite, small, 1e-9).conform, what + ": a smaller set misses data");
        // a measurement moved by one is outside
        const Tensor y = *suite.y();
        std::vector<double> bump(std::size_t(y.numel()), 0.0);
        bump[7] = 1.0;
        const Trajectory perturbed(suite.u(), suite.x(), y + Tensor::like(y, bump, y.shape()), {},
                                   suite.time_step());
        check(!sys.isconform(perturbed, r.sets, 1e-9).conform, what + ": a perturbed measurement");
        // the same call gives the same sets
        const ConformResult again =
            sys.conform(suite, estimate, alg::ConformWhite{.constraints = constraints});
        check(test::close(again.scaling, r.scaling, 0), what + ": deterministic");
    }
    check(test::close(costs[0], costs[1], 1e-6), b + ": gen and half reach the same cost");
}

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    // CORA's pedestrian suite of the reference, conform with the estimates of CORA's tests
    namespace ref = matlab_reference_conform;
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory suite = test::conform::pedestrian_suite();
    const ReachProblem<> estimate = test::conform::estimate(4, 4);
    for (const auto &[constraints, fval] :
         {std::pair{"gen", ref::fval_gen}, std::pair{"half", ref::fval_half}}) {
        const ConformResult r =
            sys.conform(suite, estimate, alg::ConformWhite{.constraints = constraints});
        check(test::close(r.cost.item(), fval, 1e-6),
              b + " " + constraints + ": the cost of MATLAB CORA, " +
                  std::to_string(r.cost.item()) + " vs " + std::to_string(fval));
    }
    // the sets of the reference (R0 a point, U x V) make the suite conformant
    ReachProblem<> truth;
    truth.initial_set = Zonotope(Tensor::zeros({4}), Tensor::zeros({1, 4}));
    truth.input_set = Zonotope(
        test::vec({0.1, 0.1, -0.05, -0.05}),
        Tensor({{0.2, 0, 0, 0}, {0, 0.2, 0, 0}, {0, 0, 0.1, 0}, {0, 0, 0, 0.1}, {0, 0, 0.1, 0.1}}));
    check(sys.isconform(suite, truth, 1e-9).conform, b + ": conform with the sets of the data");
}

/// Wrong problems are refused.
void wrong_problems_are_refused(const std::string &b) {
    const LinearSysDT sys = test::conform::pedestrian();
    Rng rng(4);
    const Zonotope R0(Tensor::zeros({4}), Tensor::eye(4) * 0.01);
    const Zonotope U(Tensor::zeros({4}), Tensor::eye(4) * 0.1);
    const Trajectory suite = aux_suite(sys, R0, U, 2, 2, 3, rng);
    ReachProblem<> P = test::conform::estimate(4, 4);
    check(test::raises([&] { sys.conform(suite, P, alg::ConformWhite{.constraints = "box"}); },
                       Error::wrong_value),
          b + ": unknown constraints");
    check(test::raises([&] { sys.conform(suite, P, alg::ConformWhite{.a_min = -1}); },
                       Error::wrong_value),
          b + ": a negative a_min");
    P.initial_set = Zonotope(Tensor::zeros({2}), Tensor::eye(2));
    check(test::raises([&] { sys.conform(suite, P); }, Error::dimension_mismatch),
          b + ": R0 of the wrong dimension");
    // the same result with the checks off
    const ConformResult on = sys.conform(suite, test::conform::estimate(4, 4));
    ChecksScope off(false);
    check(test::close(sys.conform(suite, test::conform::estimate(4, 4)).scaling, on.scaling, 0),
          b + ": the checks off");
}

/// Conform refuses suites and sets that do not fit the system; each message names conform.
void conform_refusals() {
    const LinearSysDT sys = test::conform::pedestrian();
    Rng rng(4);
    const Zonotope R0(Tensor::zeros({4}), Tensor::eye(4) * 0.01);
    const Zonotope U(Tensor::zeros({4}), Tensor::eye(4) * 0.1);
    const Trajectory suite = aux_suite(sys, R0, U, 2, 2, 3, rng);
    const ReachProblem<> P = test::conform::estimate(4, 4);
    const auto with = [&](const std::function<void(ReachProblem<> &)> &change) {
        ReachProblem<> Q = P;
        change(Q);
        return Q;
    };
    const Tensor u = Tensor::zeros({3, 4});
    const Trajectory states_only(u, Tensor::zeros({3, 4}), std::nullopt, {}, 0.01);
    const Trajectory wide(u, Tensor::zeros({3, 4}), Tensor::zeros({3, 3}), {}, 0.01);
    const Trajectory slow(u, Tensor::zeros({3, 4}), Tensor::zeros({3, 2}), {}, 0.02);
    const Error::Id size = Error::dimension_mismatch;
    test::refuses_all({
        // U of three inputs, and the cases below it
        {"U of three inputs",
         [&] {
             sys.conform(suite, with([](auto &Q) {
                             Q.input_set = Zonotope(Tensor::zeros({3}), Tensor::eye(3));
                         }));
         },
         size, "LinearSysDT.conform"},
        {"a suite without outputs", [&] { sys.conform(states_only, P); }, Error::wrong_value,
         "LinearSysDT.conform"},
        {"outputs of three entries", [&] { sys.conform(wide, P); }, size, "LinearSysDT.conform"},
        {"a suite sampled at 0.02", [&] { sys.conform(slow, P); }, Error::wrong_value,
         "LinearSysDT.conform"},
        // V without F, and the cases below it
        {"V without F",
         [&] {
             sys.conform(suite, with([](auto &Q) {
                             Q.noise_set = Zonotope(Tensor::zeros({1}), Tensor::eye(1));
                         }));
         },
         size, "LinearSysDT.conform"},
    });
    // a finite horizon shortens the suite to its time points
    check(sys.conform(suite, with([](auto &Q) { Q.t_final = 0.01; })).cost.defined(),
          "conform: a horizon of one step");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_sets_hold_the_data(b);
        matches_matlab_cora(b);
        wrong_problems_are_refused(b);
        // while the programs are checked the sets are proved to hold the data
        const LinProgCheckScope checked("on");
        the_sets_hold_the_data(b + ", checked");
        matches_matlab_cora(b + ", checked");
    });
    conform_refusals();
    return test::finish("linearSysDT conform");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

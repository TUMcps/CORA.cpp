// test_linear_sys_reach_from_start - the algorithms from_start and decomposition of reach
//
// Exact time points, sets that enclose random simulations (with the curvature of the input in
// every step), and a partition that loses only the coupling between the blocks.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_fromStart.m
// CORA: contDynamics/@linearSys/private/priv_reach_decomp.m
// PROPERTY: contDynamics/@linearSys/private/priv_reach_fromStart.m
// PROPERTY: contDynamics/@linearSys/private/priv_reach_decomp.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/linear_sys_steps_testing.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace test::steps;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A damped oscillator coupled to a decaying state, and a set whose generators couple them.
Tensor oscillator() { return Tensor({{-0.1, 1.0, 0.0}, {-1.0, -0.1, 0.0}, {0.0, 0.0, -0.5}}); }
const std::vector<std::array<int64_t, 2>> kBlocks{{0, 1}, {2, 2}};

Zonotope separate_set() {
    return {test::vec({1.0, 0.5, -1.0}),
            Tensor({{0.2, 0.0, 0.0}, {0.0, 0.1, 0.0}, {0.0, 0.0, 0.3}})};
}

Zonotope coupled_set() {
    return {test::vec({1.0, 0.5, -1.0}),
            Tensor({{0.2, 0.0, 0.0}, {0.0, 0.1, 0.0}, {0.1, 0.0, 0.3}})};
}

/// The interval enclosures of two sets agree up to tol.
bool same_box(const Zonotope &a, const Zonotope &b, double tol) {
    return test::close(a.interval().inf(), b.interval().inf(), tol) &&
           test::close(a.interval().sup(), b.interval().sup(), tol);
}

/// Without an input the time points are e^{A k dt} X0, as for every algorithm.
void the_time_points_are_exact(const std::string &b) {
    const LinearSys sys(oscillator());
    const ReachProblem<> problem{.initial_set = separate_set(), .t_final = 1.0};
    const ReachSet<> R = sys.reach(problem, alg::FromStart{.time_step = 0.1, .taylor_terms = 8});
    check(R.time_point.size() == 11 && R.time_interval.size() == 10, b + ": the number of sets");
    for (std::size_t k = 0; k < R.time_point.size(); ++k) {
        const Tensor flow_k = (oscillator() * (0.1 * double(k))).expm();
        check(same_box(R.time_point[k], separate_set().linear_map(flow_k), 1e-12),
              b + ": time point " + std::to_string(k));
    }
    // the time points do not depend on how the state is split, without coupling
    const ReachSet<> D = sys.reach(
        problem, alg::Decomposition{.time_step = 0.1, .taylor_terms = 8, .partition = kBlocks});
    for (std::size_t k = 0; k < R.time_point.size(); ++k) {
        check(same_box(D.time_point[k], R.time_point[k], 1e-12),
              b + ": decomposed point " + std::to_string(k));
        if (k < R.time_interval.size()) {
            check(same_box(D.time_interval[k], R.time_interval[k], 1e-12),
                  b + ": decomposed interval " + std::to_string(k));
        }
    }
}

/// A coupling between the blocks is lost by the partition: the sets grow, and still contain the
/// old.
void the_partition_loses_the_coupling(const std::string &b) {
    const LinearSys sys(oscillator());
    const ReachProblem<> problem{.initial_set = coupled_set(), .t_final = 1.0};
    const ReachSet<> R = sys.reach(problem, alg::FromStart{.time_step = 0.1, .taylor_terms = 8});
    const ReachSet<> D = sys.reach(
        problem, alg::Decomposition{.time_step = 0.1, .taylor_terms = 8, .partition = kBlocks});
    // the product of the blocks holds the coupled set: a larger support in every direction
    const std::vector<std::vector<double>> directions{{1, 0, 0}, {0, 1, 1}, {1, 0, 1}, {-1, 2, 1}};
    for (std::size_t k = 0; k < R.time_interval.size(); ++k) {
        for (const std::vector<double> &d : directions) {
            check(support(D.time_interval[k], d) >= support(R.time_interval[k], d) - 1e-12,
                  b + ": the interval grows");
        }
    }
    // along (1, 0, -1) the coupling of the first and the last state cancels in the coupled set
    const std::vector<double> across{1, 0, -1};
    const bool larger =
        support(D.time_interval[0], across) > support(R.time_interval[0], across) + 1e-3;
    check(larger, b + ": the coupling matters");
}

/// Random trajectories, at the time points and in between, stay in the sets; the oscillator and the
/// large constant input make the curvature of the input matter at every step.
void simulations_stay_inside(const std::string &b) {
    const Tensor A = oscillator(), B = Tensor::eye(3);
    const LinearSys sys(A, B);
    const Zonotope X0 = coupled_set();
    const Zonotope U(test::vec({1.0, 2.0, 0.5}), Tensor({{0.1, 0.0, 0.1}, {0.0, 0.2, 0.1}}));
    const double dt = 0.5;
    const ReachProblem<> problem{.initial_set = X0, .input_set = U, .t_final = 3.0};
    for (const alg::LinearReach &a :
         {alg::LinearReach(alg::FromStart{.time_step = dt, .taylor_terms = 8}),
          alg::LinearReach(
              alg::Decomposition{.time_step = dt, .taylor_terms = 8, .partition = kBlocks})}) {
        const ReachSet<> R = sys.reach(problem, a);
        cora::Rng rng(11);
        // samples every dt / 2: the even ones are time points, the odd ones lie inside a step
        const std::vector<Tensor> x =
            sys.simulate_random({.initial_set = Set(X0), .input_set = U, .t_final = 3.0},
                                alg::Exact{.time_step = dt / 2}, 40, rng)
                .points();
        for (std::size_t k = 0; k < x.size(); ++k) {
            if (k % 2 == 0) {
                check(R.time_point[k / 2].contains(x[k]).all(),
                      b + ": time point " + std::to_string(k / 2));
            } else {
                check(R.time_interval[k / 2].contains(x[k]).all(),
                      b + ": inside step " + std::to_string(k / 2));
            }
        }
    }
}

/// A constant input (U a single point) accumulates over the steps: x' = -x + 1 tends to 1, where
/// CORA's fromStart adds it once (docs/cora-differences.md).
void a_constant_input_accumulates(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0}}), Tensor({{1.0}}));
    const ReachProblem<> problem{
        .initial_set = origin(1), .input_set = point({1.0}), .t_final = 5.0};
    for (const alg::LinearReach &a :
         {alg::LinearReach(alg::FromStart{.time_step = 0.5, .taylor_terms = 8}),
          alg::LinearReach(
              alg::Decomposition{.time_step = 0.5, .taylor_terms = 8, .partition = {{0, 0}}})}) {
        const ReachSet<> R = sys.reach(problem, a);
        check(R.time_point.back()
                  .contains(test::vec({1.0 - std::exp(-5.0)}), "exact", default_tol(DType::float64))
                  .all(),
              b + ": the state at 5 is 1 - e^-5");
    }
}

/// x1' = a x1 + 1 from 0 is (e^a - 1) / a at t = 1: the closed form with the inverse of A lost the
/// input (x1(1) = 0, 0.888, 0.9992 and 1.00009 for the first four a with steps of 0.01).
void a_nearly_singular_system_keeps_its_input(const std::string &b) {
    const ReachProblem<> problem{
        .initial_set = origin(2), .input_set = point({1.0}), .t_final = 1.0};
    for (const double a : {1e-14, 1e-13, 1e-12, 1e-10, 1e-8, 1e-5}) {
        const LinearSys sys(Tensor({{a, 0.0}, {0.0, 2.0}}), Tensor({{1.0}, {0.0}}));
        const double x1 = std::expm1(a) / a;
        for (const double dt : {0.1, 0.01}) {
            for (const alg::LinearReach &method :
                 {alg::LinearReach(alg::FromStart{.time_step = dt}),
                  alg::LinearReach(
                      alg::Decomposition{.time_step = dt, .partition = {{0, 0}, {1, 1}}}),
                  alg::LinearReach(alg::Standard{.time_step = dt}),
                  alg::LinearReach(alg::WrappingFree{.time_step = dt})}) {
                // off by the accuracy that the closed form is accepted with, and tight
                const Interval I = sys.reach(problem, method).time_point.back().interval();
                const double lo = I.inf().data()[0], hi = I.sup().data()[0];
                check(lo <= x1 * (1 + 2e-9) && hi >= x1 * (1 - 2e-9) && hi - lo < 1e-3,
                      b + ": x1(1) with steps of " + std::to_string(dt));
            }
        }
    }
}

/// A partition that is empty, has a gap or stops short is refused; with the checks off, the same
/// sets.
void checks_and_their_switch(const std::string &b) {
    const LinearSys sys(oscillator());
    const ReachProblem<> problem{.initial_set = separate_set(), .t_final = 0.5};
    const auto run = [&](const std::vector<std::array<int64_t, 2>> &partition) {
        sys.reach(problem, alg::Decomposition{.time_step = 0.1, .partition = partition});
    };
    check(test::raises([&] { run({}); }, Error::wrong_value), b + ": no partition");
    check(test::raises([&] { run({{0, 0}, {2, 2}}); }, Error::wrong_value), b + ": a gap");
    check(test::raises([&] { run({{0, 1}}); }, Error::wrong_value), b + ": it stops short");
    check(test::raises([&] { sys.reach(problem, alg::FromStart{.time_step = 0.0}); },
                       Error::wrong_value),
          b + ": time_step 0");
    const Tensor on =
        (sys.reach(problem, alg::FromStart{.time_step = 0.1}).time_interval.back()).center();
    ChecksScope off(false);
    check(test::close(
              (sys.reach(problem, alg::FromStart{.time_step = 0.1}).time_interval.back()).center(),
              on, 0),
          b + ": the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_time_points_are_exact(b);
        the_partition_loses_the_coupling(b);
        simulations_stay_inside(b);
        a_constant_input_accumulates(b);
        a_nearly_singular_system_keeps_its_input(b);
        checks_and_their_switch(b);
    });
    return test::finish("linear_sys reach from_start");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

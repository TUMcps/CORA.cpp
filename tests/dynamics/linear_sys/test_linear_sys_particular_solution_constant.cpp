// test_linear_sys_particular_solution_constant - the solution of a constant input
//
// The closed form for an invertible A, the truncated series with remainder for a singular one.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/particularSolution_constant.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/linear_sys_steps_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace test::steps;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A^-1 (e^{A dt} - I) u = ((1 - e^-dt) / 1, (1 - e^-2dt) / 2) for u = (1, 1), without a remainder.
void an_invertible_a_integrates_in_closed_form(const std::string &b) {
    const ConstantSolution P =
        LinearSys(diagonal()).particular_solution_constant(point({1.0, 1.0}), kStep, kTerms);
    check(test::close(P.time_point.center().expand_dims(-1),
                      {1 - std::exp(-kStep), (1 - std::exp(-2 * kStep)) / 2}, 1e-14),
          b + ": the end of the step");
    check(P.time_point.nr_generators() == 0, b + ": exact, no remainder");
    // the enclosure holds the origin, the end of the step and the curvature of the input
    check(P.time_interval.contains(test::vec({0.0, 0.0})), b + ": the origin");
    check(P.time_interval.contains(P.time_point.center()), b + ": the end");
}

/// The double integrator is singular: x' = x2 + 0, with x2' = u, the series ends after A^1.
void a_singular_a_sums_the_series(const std::string &b) {
    const ConstantSolution P =
        LinearSys(integrator()).particular_solution_constant(point({0.0, 1.0}), kStep, kTerms);
    // (dt I + A dt^2/2) (0, 1)
    check(test::close(P.time_point.center().expand_dims(-1), {kStep * kStep / 2, kStep}, 1e-15),
          b + ": the series");
    // the curvature G u is a box below zero in the first state, where the velocity curves the path
    check(support(P.input_curvature, {-1, 0}) > 1e-4 &&
              std::abs(support(P.input_curvature, {0, 1})) < 1e-15,
          b + ": the curvature");
    check(P.time_interval.contains(test::vec({0.0, 0.0})) &&
              P.time_interval.contains(P.time_point.center()),
          b + ": the enclosure");
}

/// Near a singular A the rounding of e^{A dt} - I is multiplied by A^-1: x1' = 1e-14 x1 + 1 gave 0
/// or 0.0888 after a step of 0.01 or 0.1. The series holds the solution, dt.
void a_nearly_singular_a_sums_the_series(const std::string &b) {
    for (const double a : {1e-14, 1e-15, -3e-13, 1e-11, 1e-6}) {
        for (const double dt : {0.1, 0.01, 1e-3}) {
            const LinearSys sys(Tensor({{a, 0.0}, {0.0, 2.0}}));
            const ConstantSolution P =
                sys.particular_solution_constant(point({1.0, 1.0}), dt, kTerms);
            const Interval I = P.time_point.interval();
            const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
            const double x1 = std::expm1(a * dt) / a, x2 = std::expm1(2 * dt) / 2;
            // up to the accuracy that the closed form is accepted with, and not much wider
            check(lo[0] <= x1 * (1 + 1e-9) && hi[0] >= x1 * (1 - 1e-9) &&
                      lo[1] <= x2 * (1 + 1e-9) && hi[1] >= x2 * (1 - 1e-9),
                  b + ": the solution at A = " + std::to_string(a) +
                      ", dt = " + std::to_string(dt));
            check(hi[0] - lo[0] < 1e-3 * dt && hi[1] - lo[1] < 1e-3 * dt, b + ": a tight set");
        }
    }
}

/// The origin adds nothing; a set U is mapped as a whole.
void the_origin_and_a_set(const std::string &b) {
    const LinearSys sys(diagonal());
    const ConstantSolution zero = sys.particular_solution_constant(origin(2), kStep, kTerms);
    check(zero.time_point.representsa("origin") && zero.input_curvature.representsa("origin") &&
              zero.time_interval.representsa("origin"),
          b + ": the origin stays");
    const Zonotope U(test::vec({0.0, 0.0}), Tensor({{1.0, 0.0}}));
    const ConstantSolution P = sys.particular_solution_constant(U, kStep, kTerms);
    check(test::close(support(P.time_point, {1, 0}), 1 - std::exp(-kStep), 1e-14),
          b + ": a set is mapped by the integral");
}

/// A set of the wrong dimension, a step of zero and a batch of systems are refused.
void checks_and_their_switch(const std::string &b) {
    const LinearSys sys(diagonal());
    // the dimension, the step and the batch are refused
    check(test::raises([&] { sys.particular_solution_constant(origin(3), kStep, kTerms); },
                       Error::dimension_mismatch),
          b + ": a set of three dimensions");
    check(test::raises([&] { sys.particular_solution_constant(origin(2), 0.0, kTerms); },
                       Error::wrong_value),
          b + ": time_step 0");
    const Tensor batch =
        Tensor::concat({diagonal().expand_dims(0), integrator().expand_dims(0)}, 0);
    check(test::raises(
              [&] { LinearSys(batch).particular_solution_constant(origin(2), kStep, kTerms); },
              Error::not_supported),
          b + ": a batch of systems");
    // the checks off give the same end of the step
    const Tensor on =
        (sys.particular_solution_constant(point({1.0, 1.0}), kStep, kTerms).time_point).center();
    ChecksScope off(false);
    check(
        test::close((sys.particular_solution_constant(point({1.0, 1.0}), kStep, kTerms).time_point)
                        .center(),
                    on, 0),
        b + ": the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        an_invertible_a_integrates_in_closed_form(b);
        a_singular_a_sums_the_series(b);
        a_nearly_singular_a_sums_the_series(b);
        the_origin_and_a_set(b);
        checks_and_their_switch(b);
    });
    return test::finish("linear_sys particular_solution_constant");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

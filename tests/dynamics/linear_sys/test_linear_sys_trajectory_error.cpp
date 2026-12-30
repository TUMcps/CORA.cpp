// test_linear_sys_trajectory_error - the error of a linearized trajectory
//
// At the expansion point only the remainder of the series is left.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// PROPERTY: contDynamics/@linearSys/trajectoryError.m
// CORA: contDynamics/@linearSys/trajectoryError.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/flow_testing.h"
#include "dynamics/linear_sys/linear_sys_steps_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace test::steps;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

Tensor matrix() { return Tensor({{-1.0, 2.0}, {-2.0, -1.0}}); }
constexpr double kTime = 0.3;
constexpr int kOrder = 12;

Zonotope start_set() { return {test::vec({1.0, 0.5}), Tensor({{0.1, 0.0}, {0.0, 0.1}})}; }

/// For t_min = t_max = t_c = t and a point start set every term of the series cancels but the
/// remainder: the error set is a few 1e-11, c_tilde is (e^{At} - I - At)' n and d_tilde is n'
/// (e^{At} - I - At) x0.
void at_the_expansion_point_only_the_series_remains(const std::string &b) {
    const Tensor n = test::vec({1.0, -0.5}), zero = test::vec({0.0, 0.0});
    const TrajectoryError e = LinearSys(matrix()).trajectory_error({zero, zero}, zero, start_set(),
                                                                   kTime, kTime, kTime, kOrder, n);
    const Zonotope point = Zonotope(start_set().center(), Tensor::zeros({0, 2}));
    const TrajectoryError p = LinearSys(matrix()).trajectory_error({zero, zero}, zero, point, kTime,
                                                                   kTime, kTime, kOrder, n);
    check(support(p.error, {1, 1}) < 1e-8 && support(p.error, {-1, 1}) < 1e-8,
          b + ": the error set");
    const Tensor beyond = (matrix() * kTime).expm() - Tensor::eye(2) - matrix() * kTime;
    const Tensor c_center = (e.c_tilde.inf() + e.c_tilde.sup()) * 0.5;
    check(test::close(c_center, beyond.matrix_transpose().matmul(n.expand_dims(-1)).squeeze(-1),
                      1e-9),
          b + ": c_tilde");
    const double d_center = ((e.d_tilde.inf() + e.d_tilde.sup()) * 0.5).item();
    check(test::close(
              d_center,
              n.expand_dims(-2).matmul(beyond).matmul(start_set().center().expand_dims(-1)).item(),
              1e-9),
          b + ": d_tilde");
    // one value of the flow stands for both
    const TrajectoryError same = LinearSys(matrix()).trajectory_error(
        {zero}, zero, start_set(), kTime, kTime, kTime, kOrder, n);
    check(test::close(same.error.generators(), e.error.generators(), 0), b + ": one flow value");
}

/// A wider time interval widens the error set, and the flows f1 and f2 shift it at the time t by
/// t (f1 - f2).
void the_time_widens_and_the_flow_shifts_the_error(const std::string &b) {
    const LinearSys sys(matrix());
    const Tensor n = test::vec({1.0, 0.0}), zero = test::vec({0.0, 0.0});
    const auto error = [&](double t_min, double t_max, const Tensor &f2) {
        return sys.trajectory_error({zero, f2}, zero, start_set(), t_min, t_max, kTime, kOrder, n);
    };
    const auto width = [&](double t_min, double t_max) {
        const Zonotope e = error(t_min, t_max, zero).error;
        return support(e, {1, 0}) + support(e, {-1, 0});
    };
    check(width(0.2, 0.4) > width(kTime, kTime) + 1e-4, b + ": a wider time interval");
    // the flow gap f1 - f2 = (-0.1, 0.2)
    const TrajectoryError at = error(kTime, kTime, zero);
    const TrajectoryError moved = error(kTime, kTime, test::vec({0.1, -0.2}));
    check(test::close(moved.error.center() - at.error.center(),
                      test::vec({-0.1 * kTime, 0.2 * kTime}), 1e-12),
          b + ": the flows shift the error");
    check(test::close((moved.d_tilde.inf() - at.d_tilde.inf()).item(), 0.1 * kTime, 1e-12),
          b + ": the flows shift the offset");
}

/// An order of zero, a third flow value and a vector of the wrong size are refused.
void checks_and_their_switch(const std::string &b) {
    const LinearSys sys(matrix());
    const Tensor n = test::vec({1.0, 0.0}), zero = test::vec({0.0, 0.0});
    const auto call = [&](const std::vector<Tensor> &f, int order, const Tensor &u) {
        return sys.trajectory_error(f, u, start_set(), kTime, kTime, kTime, order, n);
    };
    check(test::raises([&] { call({zero}, 0, zero); }, Error::wrong_value), b + ": order 0");
    check(
        test::raises([&] { sys.trajectory_error({zero}, zero, start_set(), -0.1, 0.1, 0.0, 3, n); },
                     Error::wrong_value),
        b + ": a negative start time");
    check(test::raises([&] { call({zero, zero, zero}, 3, zero); }, Error::wrong_value),
          b + ": three flow values");
    check(test::raises([&] { call({zero}, 3, test::vec({0.0})); }, Error::dimension_mismatch),
          b + ": u of one entry");
    const Tensor on = (call({zero}, 3, zero).error).center();
    ChecksScope off(false);
    check(test::close((call({zero}, 3, zero).error).center(), on, 0),
          b + ": the same with the checks off");
}

/// Random systems: an integrated run x(t) minus x0 + t (A (x0 - c) + the slope of the center's run)
/// lies in the error set, and (e^{At} - I - At)' n in c_tilde. A small set, a short interval and
/// order 2, so that the remainder of the series is what holds the runs.
void random_runs_lie_in_the_error_set() {
    Rng rng(4);
    for (int seed = 1; seed <= 6; ++seed) {
        const std::vector<double> A = rng.uniform(4, -2.0, 2.0), u = rng.uniform(2, -1.0, 1.0);
        const std::vector<double> c = rng.uniform(2, -1.0, 1.0), n = rng.uniform(2, -1.0, 1.0);
        const double t_max = rng.uniform(0.2, 0.5), t_min = 0.99 * t_max;
        const auto flow = [&](const std::vector<double> &x, double) {
            return std::vector<double>{A[0] * x[0] + A[1] * x[1] + u[0],
                                       A[2] * x[0] + A[3] * x[1] + u[1]};
        };
        const Zonotope R0(test::vec(c), Tensor({{0.002, 0.0}, {0.0, 0.001}}));
        const Tensor zero = test::vec({0.0, 0.0});
        const TrajectoryError e =
            LinearSys(Tensor::from_data(A, {2, 2}))
                .trajectory_error({zero}, test::vec(u), R0, t_min, t_max, t_min, 2, test::vec(n));
        // runs from random points, at the end of the interval and inside it
        for (int k = 0; k < 20; ++k) {
            const std::vector<double> x0 = {c[0] + 0.002 * rng.uniform(-1.0, 1.0),
                                            c[1] + 0.001 * rng.uniform(-1.0, 1.0)};
            const double t = k % 2 == 0 ? t_max : rng.uniform(t_min, t_max);
            const std::vector<double> x = test::flow(flow, x0, t);
            const std::vector<double> mid = test::flow(flow, c, t_min);
            const std::vector<double> y = {x0[0] - c[0], x0[1] - c[1]};
            std::vector<double> off(2);
            for (std::size_t i = 0; i < 2; ++i) {
                const double slope =
                    A[2 * i] * y[0] + A[2 * i + 1] * y[1] + (mid[i] - c[i]) / t_min;
                off[i] = x[i] - x0[i] - t * slope;
            }
            check(e.error.contains(test::vec(off), "exact", 1e-9).all(),
                  "seed " + std::to_string(seed) + ": the error of a run");
            // along the normal it is c' x0 - d with bounds of c and d
            const Tensor start = test::vec(x0);
            const double top = e.c_tilde.support_function(start).item() - e.d_tilde.inf().item();
            const double along = n[0] * off[0] + n[1] * off[1];
            check(along <= top + 1e-9 && along >= -e.c_tilde.support_function(start * -1.0).item() -
                                                      e.d_tilde.sup().item() - 1e-9,
                  "seed " + std::to_string(seed) + ": the error along the normal");
        }
        // the coefficient of the start: column j of e^{At} - I - A t from the unit vector
        const Interval C = e.c_tilde;
        // each column against the integrated homogeneous solution
        for (std::size_t j = 0; j < 2; ++j) {
            const auto homogeneous = [&](const std::vector<double> &x, double) {
                return std::vector<double>{A[0] * x[0] + A[1] * x[1], A[2] * x[0] + A[3] * x[1]};
            };
            std::vector<double> unit(2, 0.0);
            unit[j] = 1;
            const std::vector<double> x = test::flow(homogeneous, unit, t_max);
            const double value =
                n[0] * (x[0] - unit[0] - t_max * A[j]) + n[1] * (x[1] - unit[1] - t_max * A[2 + j]);
            check(C.inf().data()[j] - 1e-9 <= value && value <= C.sup().data()[j] + 1e-9,
                  "seed " + std::to_string(seed) + ": c_tilde");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    random_runs_lie_in_the_error_set();
    test::for_each_backend([](const std::string &b) {
        at_the_expansion_point_only_the_series_remains(b);
        the_time_widens_and_the_flow_shifts_the_error(b);
        checks_and_their_switch(b);
    });
    return test::finish("linear_sys trajectory_error");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

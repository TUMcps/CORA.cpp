// test_nonlinear_sys_reach_split - the algorithm "linearization_split" of NonlinearSys::reach
//
// With a bound far above the errors the sets are those of linearization; with a tight one the sets
// are split, every step time has several of them, and together they hold the simulated states.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_select.m
// PROPERTY: contDynamics/@contDynamics/private/priv_select.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x1' = 1 - 2 x1 + 1.5 x1^2 x2, x2' = x1 - 1.5 x1^2 x2.
NonlinearSys brusselator() {
    return NonlinearSys(
        [](const std::vector<Expr> &x) {
            return std::vector<Expr>{1 - 2 * x[0] + 1.5 * x[0] * x[0] * x[1],
                                     x[0] - 1.5 * x[0] * x[0] * x[1]};
        },
        2);
}

/// Whether the state p (2) lies in some set of R at the time t of a step time.
bool aux_in_union(const ReachSet<> &R, double t, const Tensor &p) {
    for (std::size_t i = 0; i < R.time_point.size(); ++i) {
        const double at =
            R.time_point_times.empty() ? double(i) * R.time_step : R.time_point_times[i][0];
        if (std::abs(at - t) < 1e-9 && R.time_point[i].contains(p, "exact", 1e-8).all()) {
            return true;
        }
    }
    return false;
}

/// The sets with a loose bound are those of linearization, with a tight one they are split.
void the_sets_are_split_where_the_error_is_large(const std::string &b) {
    const NonlinearSys sys = brusselator();
    const Zonotope X0(test::vec({1.0, 0.5}), Tensor({{0.15, 0.0}, {0.0, 0.15}}));
    const ReachProblem<> problem{.initial_set = X0, .t_final = 0.3};
    const ReachSet<> plain = sys.reach(problem, alg::Linearization{.time_step = 0.05});
    const ReachSet<> loose =
        sys.reach(problem, alg::LinearizationSplit{.time_step = 0.05, .max_error = {10.0, 10.0}});
    check(loose.time_point.size() == plain.time_point.size(), b + ": no split");
    const Interval a = loose.time_point.back().interval(), c = plain.time_point.back().interval();
    check(test::close(a.inf(), c.inf(), 1e-9) && test::close(a.sup(), c.sup(), 1e-9),
          b + ": the sets of linearization");
    const ReachSet<> split =
        sys.reach(problem, alg::LinearizationSplit{.time_step = 0.05, .max_error = {4e-3, 4e-3}});
    check(split.time_point.size() > plain.time_point.size(), b + ": split");
    check(split.time_interval.size() == split.time_interval_times.size() &&
              split.time_point.size() == split.time_point_times.size(),
          b + ": a time per set");
    // every simulated state lies in a set of its time
    Rng rng(3);
    const Tensor V = X0.rand_point(20, rng);
    const auto T =
        sys.simulate({.initial_state = V, .t_final = 0.3}, alg::RungeKutta4{.time_step = 0.05});
    for (std::size_t k = 0; k < T.points().size(); ++k) {
        for (int64_t j = 0; j < 20; ++j) {
            const Tensor p = T.points()[k].slice(0, j, j + 1).squeeze(0);
            check(aux_in_union(split, double(k) * 0.05, p), b + ": enclosed");
        }
    }
}

/// The bounds are checked and a run that needs too many sets gives up.
void invalid_bounds_are_refused(const std::string &b) {
    const NonlinearSys sys = brusselator();
    const Zonotope X0(test::vec({1.0, 0.5}), Tensor({{0.15, 0.0}, {0.0, 0.15}}));
    const ReachProblem<> problem{.initial_set = X0, .t_final = 0.1};
    check(test::raises([&] { sys.reach(problem, alg::LinearizationSplit{.time_step = 0.05}); },
                       Error::wrong_value),
          b + ": no bound");
    check(test::raises(
              [&] {
                  sys.reach(problem, alg::LinearizationSplit{.time_step = 0.05,
                                                             .max_sets = 4,
                                                             .max_error = {1e-12, 1e-12}});
              },
              Error::reach_set_explosion),
          b + ": too many sets");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_sets_are_split_where_the_error_is_large(b);
        invalid_bounds_are_refused(b);
    });
    return test::finish("nonlinear_sys reach linearization_split");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

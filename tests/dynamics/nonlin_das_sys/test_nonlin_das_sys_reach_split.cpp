// test_nonlin_das_sys_reach_split - split and third order of the DAE reach
//
// x' = y, 0 = y - x^2 has the solution x(t) = x0 / (1 - t x0): the sets of the split run and of the
// third order hold it at every step time.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinDASys/private/priv_select.m
// CORA: contDynamics/@nonlinDASys/private/priv_linError_thirdOrder.m
// PROPERTY: contDynamics/@nonlinDASys/private/priv_select.m
// PROPERTY: contDynamics/@nonlinDASys/private/priv_linError_thirdOrder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// x' = y, 0 = y - x^2.
NonlinDASys square_system() {
    return NonlinDASys(
        [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0] * x[0]}; }, 1, 0,
        1);
}

/// Whether the exact states of the ends and the middle of X0 lie in a set of every step time.
bool aux_encloses(const ReachSet<> &R, double lo, double hi, double dt) {
    bool ok = true;
    // every state at every step time
    for (int k = 0;
         k <= int(std::lround(R.time_point_times.empty() ? double(R.time_point.size() - 1)
                                                         : R.time_point_times.back()[0] / dt));
         ++k) {
        const double t = k * dt;
        for (const double x0 : {lo, 0.5 * (lo + hi), hi}) {
            // the state x(t) = x0 / (1 - t x0) in one set of the time
            bool found = false;
            for (std::size_t i = 0; i < R.time_point.size(); ++i) {
                const double at =
                    R.time_point_times.empty() ? double(i) * dt : R.time_point_times[i][0];
                found =
                    found ||
                    (std::abs(at - t) < 1e-9 &&
                     R.time_point[i].contains(test::vec({x0 / (1 - t * x0)}), "exact", 1e-9).all());
            }
            // every time needs a set with the state
            ok = ok && found;
        }
    }
    return ok;
}

void split_and_third_order_hold_the_states(const std::string &b) {
    const NonlinDASys sys = square_system();
    const Zonotope X0(test::vec({1.0}), Tensor({{0.2}}));
    const ReachProblem<> problem{.initial_set = X0, .t_final = 0.2, .y0_guess = test::vec({1.0})};
    // split at an error of 2e-3
    const ReachSet<> split =
        sys.reach(problem, alg::DaeLinearizationSplit{.time_step = 0.02, .max_error_x = {2e-3}});
    check(split.time_point.size() > 11, b + ": split");
    check(aux_encloses(split, 0.8, 1.2, 0.02), b + ": split encloses");
    check(split.algebraic.size() == split.time_interval.size(), b + ": y per set");
    // the third order, and its width against the second
    const ReachSet<> third = sys.reach(problem, alg::DaeLinearization{.time_step = 0.02,
                                                                      .tensor_order = 3,
                                                                      .error_order = 10,
                                                                      .intermediate_order = 10});
    check(third.time_point.size() == 11 && aux_encloses(third, 0.8, 1.2, 0.02),
          b + ": tensor_order 3 encloses");
    const ReachSet<> second = sys.reach(problem, alg::DaeLinearization{.time_step = 0.02});
    const Interval a = third.time_point.back().interval(), c = second.time_point.back().interval();
    check((a.sup() - a.inf()).item() <= (c.sup() - c.inf()).item() + 1e-9, b + ": and is no wider");
    // random initial states of [0.8, 1.2] in both runs
    Rng rng(4);
    for (const double x0 : rng.uniform(std::size_t{10}, 0.8, 1.2)) {
        check(aux_encloses(split, x0, x0, 0.02) && aux_encloses(third, x0, x0, 0.02),
              b + ": random states enclosed");
    }
    // wrong bounds and orders
    check(test::raises(
              [&] {
                  sys.reach(problem, alg::DaeLinearizationSplit{.time_step = 0.02,
                                                                .max_error_x = {1.0, 1.0}});
              },
              Error::wrong_value),
          b + ": a bound per state");
    check(test::raises(
              [&] {
                  sys.reach(problem, alg::DaeLinearization{.time_step = 0.02, .tensor_order = 3});
              },
              Error::wrong_value),
          b + ": tensor_order 3 needs its orders");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { split_and_third_order_hold_the_states(b); });
    return test::finish("nonlin_das_sys reach split and third order");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_linear_sys_simulate_random_falsify - the extreme trajectories of "falsify"
//
// x' = -x + u from x0 in [0.9, 1.1] with u in [-0.5, 0.5]: the runs of the directions +-1 reach the
// exact extremes of x at the final time, and no run leaves them.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_simulateFalsify.m
// PROPERTY: contDynamics/@contDynamics/private/priv_simulateFalsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/algorithms/random_falsify.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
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

/// Checks the extremes of the last states of the runs against those of x' = -x + u.
void aux_check_extremes(const Trajectory &T, const std::string &b) {
    const Tensor x = *T.x();
    const int axis = int(x.ndim()) - 2;
    const int64_t K = x.size(axis);
    const std::vector<double> last = x.slice(axis, K - 1, K).reshape(Shape{x.numel() / K}).data();
    const double e = std::exp(-1.0);
    const double lo = 0.9 * e - 0.5 * (1 - e), hi = 1.1 * e + 0.5 * (1 - e);
    const double mn = *std::min_element(last.begin(), last.end()),
                 mx = *std::max_element(last.begin(), last.end());
    check(std::abs(mn - lo) < 1e-3 && std::abs(mx - hi) < 1e-3, b + ": the extremes are reached");
}

void the_runs_reach_the_extremes(const std::string &b) {
    const Zonotope X0(test::vec({1.0}), Tensor({{0.1}})), U(test::vec({0.0}), Tensor({{0.5}}));
    const ReachProblem<Set> problem{.initial_set = X0, .input_set = U, .t_final = 1.0};
    const LinearSys linear(Tensor({{-1.0}}), Tensor({{1.0}}));
    Rng rng(1);
    aux_check_extremes(linear.simulate_random(problem, alg::RandomFalsify{}, 4, rng),
                       b + " linear");
    // the same system as a nonlinear one
    const NonlinearSys nonlinear(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{-1 * x[0] + u[0]};
        },
        1, 1);
    aux_check_extremes(nonlinear.simulate_random(problem, alg::RandomFalsify{}, 4, rng),
                       b + " nonlinear");
    check(test::raises(
              [&] { linear.simulate_random(problem, alg::RandomFalsify{.dims = {3}}, 4, rng); },
              Error::wrong_value),
          b + ": a dimension that is none");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_runs_reach_the_extremes(b); });
    return test::finish("linear_sys simulate_random falsify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

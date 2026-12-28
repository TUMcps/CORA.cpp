// test_nonlin_das_sys_reach_adaptive - the reach of an algebraic system with tuned step sizes
//
//   STATED PROPERTY  x' = -x + y + u, 0 = y - x^2 / 4: the exact states and algebraic variables lie
//   in
//              the sets, from full, degenerate and point initial sets
//   HAND       the steps cover the horizon, and differ in length; a start time is an offset
//   ERROR      an input per step, a horizon of 0, a single step with the adaptive algorithm

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/reach_adaptive.m
// PROPERTY: contDynamics/@nonlinDASys/reach_adaptive.m
// CORA: contDynamics/@nonlinDASys/linReach_adaptive.m
// PROPERTY: contDynamics/@nonlinDASys/linReach_adaptive.m
// CORA: contDynamics/@nonlinDASys/private/priv_abstractionError_adaptive.m
// PROPERTY: contDynamics/@nonlinDASys/private/priv_abstractionError_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<tensor::Expr>;

/// x' = -x + y, 0 = y - x^2 / 4, and a second state x2' = -x2 + u.
NonlinDASys aux_system() {
    return NonlinDASys([](const Vars &x, const Vars &y,
                          const Vars &u) { return Vars{-1 * x[0] + y[0], -1 * x[1] + u[0]}; },
                       [](const Vars &x, const Vars &y, const Vars &) {
                           return Vars{y[0] - 0.25 * (x[0] * x[0])};
                       },
                       2, 1, 1);
}

/// The first state at time t: 1 / x has the solution 1/4 + (1 / x0 - 1/4) e^t.
double aux_first(double x0, double t) { return 1 / (0.25 + (1 / x0 - 0.25) * std::exp(t)); }

/// The second state at time t under the constant input u.
double aux_second(double x0, double u, double t) { return u + (x0 - u) * std::exp(-t); }

/// The exact states and algebraic variables lie in the sets from [1 +- r1] x [2 +- r2].
void aux_encloses(double r1, double r2, const std::string &name) {
    std::vector<std::vector<double>> rows;
    ReachProblem<> problem{.initial_set = Zonotope(vec({1.0, 2.0}), Tensor({{r1, 0.0}, {0.0, r2}})),
                           .input_set = Zonotope(vec({0.5}), Tensor({{0.1}})),
                           .t_final = 1,
                           .y0_guess = vec({0.2})};
    const ReachSet<> R = aux_system().reach(problem, alg::DaeLinearizationAdaptive{});
    check(R.time.size() == R.time_point.size() && close(R.time.back(), 1.0) &&
              R.algebraic.size() == R.time_interval.size(),
          name + ": the steps cover the horizon");
    Rng rng(4);
    for (int k = 0; k < 40; ++k) {
        const std::vector<double> r = rng.uniform(4, -1.0, 1.0);
        const double x1 = 1 + r1 * r[0], x2 = 2 + r2 * r[1], u = 0.5 + 0.1 * r[2];
        const auto step = std::size_t((r[3] + 1) / 2 * double(R.time_interval.size()));
        const double end = R.time[step + 1], mid = (R.time[step] + end) / 2;
        // y at the middle of the step, x1^2 / 4
        const double y = std::pow(aux_first(x1, mid), 2) / 4;
        check(R.time_point[step + 1].contains(vec({aux_first(x1, end), aux_second(x2, u, end)}),
                                              "exact", 1e-9) &&
                  R.time_interval[step].contains(vec({aux_first(x1, mid), aux_second(x2, u, mid)}),
                                                 "exact", 1e-9),
              name + ": an exact state is inside");
        check(R.algebraic[step].contains(vec({y}), "exact", 1e-9),
              name + ": its algebraic variable is inside");
    }
    // the exact set shrinks: so do the sets
    check(R.time_point.back().interval().ball_radius().item() < 0.1 + 0.8 * std::hypot(r1, r2),
          name + ": the sets do not grow");
}

/// x' = -x beside 0 = y - x^2: without a linearization error the steps cover the horizon too.
void aux_linear() {
    const NonlinDASys sys(
        [](const Vars &x, const Vars &, const Vars &) { return Vars{-1 * x[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0] * x[0]}; }, 1, 0,
        1);
    const ReachSet<> R = sys.reach({.initial_set = Zonotope(vec({1.0}), Tensor({{0.1}})),
                                    .t_final = 0.5,
                                    .y0_guess = vec({1.0})},
                                   alg::DaeLinearizationAdaptive{});
    check(close(R.time.back(), 0.5) && R.time_interval.size() < 100 &&
              R.time_point.back().contains(vec({1.1 * std::exp(-0.5)}), "exact", 1e-9),
          "linear dynamics");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_encloses(0.1, 0.2, "a full set");
    aux_encloses(0.1, 0.0, "a degenerate set");
    aux_encloses(0.0, 0.0, "a point");
    aux_linear();
    // the same sets from another start time, and by name
    ReachProblem<> problem{.initial_set = Zonotope(vec({1.0, 2.0}), Tensor({{0.1, 0.0}})),
                           .t_final = 0.5,
                           .y0_guess = vec({0.2})};
    const ReachSet<> A = aux_system().reach(problem, alg::DaeLinearizationAdaptive{});
    ReachProblem<> later = problem;
    later.t_start = 2;
    later.t_final = 2.5;
    const ReachSet<> B = aux_system().reach(later, "dae_linearization_adaptive");
    check(A.time_point.back().generators().data() == B.time_point.back().generators().data(),
          "a start time is an offset");
    // errors
    ReachProblem<> rows = problem, none = problem;
    rows.input = Tensor({{0.0}, {1.0}});
    none.t_final = 0;
    const alg::DaeLinearizationAdaptive adaptive;
    check(
        test::raises([&] { aux_system().reach(rows, adaptive); }, Error::not_supported) &&
            test::raises([&] { aux_system().reach(none, adaptive); }, Error::wrong_value) &&
            test::raises([&] { aux_system().init_reach(problem, adaptive); }, Error::not_supported),
        "refused: an input per step, no horizon, a single step");
    return test::finish("nonlin_das_sys reach_adaptive");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

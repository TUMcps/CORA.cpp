// test_nonlin_das_sys_output_set - the outputs of the reachable sets
//
//   HAND       the output y alone and the output u alone move with the sets of y and of u
//   STATED PROPERTY  z = x y + u of exact runs lies in the sets, both tensor orders
//   ERROR      a reachable set without algebraic variables

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/outputSet.m
// PROPERTY: contDynamics/@nonlinDASys/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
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

/// x' = -x, 0 = y - x^2 / 4 with the output equation h.
template <class Output>
NonlinDASys aux_system(const Output &h) {
    return NonlinDASys(
        [](const Vars &x, const Vars &, const Vars &u) { return Vars{-1 * x[0] + 0.0 * u[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) {
            return Vars{y[0] - 0.25 * (x[0] * x[0])};
        },
        1, 1, 1, h, 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const ReachProblem<> problem{.initial_set = Zonotope(vec({1.0}), Tensor({{0.2}})),
                                 .input_set = Zonotope(vec({0.5}), Tensor({{0.1}})),
                                 .t_final = 0.2,
                                 .y0_guess = vec({0.2})};
    // the outputs y and u: the sets of y and of u
    const NonlinDASys of_y =
        aux_system([](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; });
    const NonlinDASys of_u =
        aux_system([](const Vars &, const Vars &, const Vars &u) { return Vars{u[0]}; });
    const alg::DaeLinearization alg{.time_step = 0.05};
    const ReachSet<> R = of_y.reach(problem, alg);
    check(of_y.has_output_equation() && of_y.output_dim() == 1, "the output equation");
    check(close(of_y.output_set(R, problem).time_interval[1].interval().sup(),
                R.algebraic[1].interval().sup()) &&
              close(of_u.output_set(R, problem).time_point[1].interval().sup(), {0.6}) &&
              close(of_u.output_set(R, problem).time_point[1].interval().inf(), {0.4}),
          "the outputs y and u");
    // z = x y + u along exact runs x = x0 e^-t
    const NonlinDASys sys = aux_system(
        [](const Vars &x, const Vars &y, const Vars &u) { return Vars{x[0] * y[0] + u[0]}; });
    Rng rng(4);
    for (const int order : {2, 3}) {
        const ReachSet<> Z = sys.output_set(R, problem, {.tensor_order_output = order});
        for (int k = 0; k < 40; ++k) {
            const std::vector<double> r = rng.uniform(3, 0.0, 1.0);
            const auto step = std::size_t(4 * r[0]);
            const double x0 = 0.8 + 0.4 * r[1], u = 0.4 + 0.2 * r[2];
            const auto output = [&](double t) {
                return vec({std::pow(x0 * std::exp(-t), 3) / 4 + u});
            };
            check(Z.time_interval[step].contains(output(0.05 * (double(step) + 0.5)), "exact",
                                                 1e-9) &&
                      Z.time_point[step].contains(output(0.05 * double(step)), "exact", 1e-9),
                  "the output of an exact run is inside");
        }
    }
    // without an output equation, and without its computation: the states
    check(sys.output_set(R, problem, {.compute_output_set = false})
                  .time_point[0]
                  .generators()
                  .data() == R.time_point[0].generators().data(),
          "compute_output_set off: the states");
    ReachSet<> bare = R;
    bare.algebraic.clear();
    check(test::raises([&] { sys.output_set(bare, problem); }, Error::wrong_value),
          "refused: no algebraic variables");
    // the same without the checks
    ChecksScope off(false);
    check(close(of_u.output_set(R, problem).time_point[1].interval().sup(), {0.6}),
          "valid with checks off");
    return test::finish("nonlin_das_sys output_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

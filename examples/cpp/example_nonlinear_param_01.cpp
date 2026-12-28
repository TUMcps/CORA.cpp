// example_nonlinear_param_01 - reachability of a nonlinear system with an uncertain parameter
//
// A tank drains through a hole, x' = u - p sqrt(x), with the outflow coefficient p in [0.4, 0.5].
// The two algorithms bound the level for every value of p, random runs show how tight they are, and
// the coefficient is estimated from measured runs.
//
// Syntax:
//           build/examples/cpp/example_nonlinear_param_01
//
// Outputs:
//           the ranges of the level at the end, and the estimated coefficient
//
// See also: example_nonlinear_reach_01_van_der_pol, the Python example of the same name

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: examples/contDynamics/nonlinParamSys/example_nonlinearParam_reach_01_tank.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <iostream>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    // Parameters ------------------------------------------------------------------------------

    // the level in [1.9, 2.1], the coefficient in [0.4, 0.5], for 2 time units
    const Zonotope X0(Tensor({2.0}), Tensor({{0.1}}));
    const Interval P(Tensor({0.4}), Tensor({0.5}));
    const double t_final = 2;


    // System ----------------------------------------------------------------------------------

    using Exprs = std::vector<tensor::Expr>;
    const NonlinParamSys tank([](const Exprs &x, const Exprs &,
                                 const Exprs &p) { return Exprs{0.3 - p[0] * sqrt(x[0])}; },
                              1, 0, 1);


    // Reachability Analysis -------------------------------------------------------------------

    const ReachProblem<> problem{.initial_set = X0, .t_final = t_final, .parameter_set = P};
    const ReachSet<> A = tank.reach(problem, alg::Linearization{.time_step = 0.05});
    const ReachSet<> B = tank.reach(problem, alg::ParamLinearization{.time_step = 0.05});
    std::cout << "linearization:       " << A.time_point.back().interval() << "\n";
    std::cout << "param_linearization: " << B.time_point.back().interval() << "\n";


    // Simulation ------------------------------------------------------------------------------

    // the ends of 100 random runs
    const Trajectory runs = tank.simulate_random(
        ReachProblem<Set>{.initial_set = X0, .t_final = t_final, .parameter_set = P}, 100);
    std::cout << "random runs end in   "
              << Interval::enclose_points(runs.points_at(runs.num_steps() - 1)) << "\n";


    // Estimation ------------------------------------------------------------------------------

    const Trajectory data =
        tank.at(Tensor({0.45}))
            .simulate({.initial_state = Tensor({{2.0}, {1.0}}), .t_final = t_final},
                      alg::RungeKutta4{.time_step = 0.1});
    std::cout << "estimated coefficient "
              << tank.estimate_parameter(data, {.multi_step = true}).item() << "\n";

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

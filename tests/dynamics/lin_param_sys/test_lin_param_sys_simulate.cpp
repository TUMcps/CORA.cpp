// test_lin_param_sys_simulate - runs of the matrices of the set
//
//   HAND       x' = a x + 1 at given parameters, one for all runs or one per run
//   STATED PROPERTY  the ends of simulate_random lie in the reachable set; equal seeds, equal runs
//   ERROR      parameters that do not fit, no input set for a system with inputs

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstdint>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// x' = a x + u, a in [-1.5, -0.5].
LinParamSys aux_system() {
    return LinParamSys(Zonotope::matrix(Tensor({{-1.0}}), Tensor({{0.5}}).expand_dims(0)),
                       Tensor({{1.0}}));
}

/// The state at 1 from x for the matrix a and the input 1.
double aux_end(double a, double x) { return std::exp(a) * x + (std::exp(a) - 1) / a; }

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // by hand: parameters 1 and -1 are a = -0.5 and a = -1.5
    const Tensor starts({{2.0}, {3.0}});
    const SimulationProblem p{.initial_state = starts, .input = vec({1.0}), .t_final = 1};
    SimulationProblem same = p, each = p;
    same.parameter = vec({1.0});
    each.parameter = Tensor({{1.0}, {-1.0}});
    const Trajectory S = aux_system().simulate(same), E = aux_system().simulate(each);
    const auto last = [](const Trajectory &t) { return t.points_at(int64_t(t.t().size()) - 1); };
    check(close(last(S), {aux_end(-0.5, 2), aux_end(-0.5, 3)}), "one parameter vector");
    check(close(last(E), {aux_end(-0.5, 2), aux_end(-1.5, 3)}), "one per run");
    check(close(last(aux_system().simulate(p)), last(aux_system().simulate(p))),
          "without parameters: the same draw at each call");
    // the reachable set holds the random runs
    const Zonotope R0(vec({2.0}), Tensor({{0.5}})), U(vec({1.0}), Tensor({{0.2}}));
    const ReachSet<> R = aux_system().reach({.initial_set = R0, .input_set = U, .t_final = 1},
                                            alg::LinParamStandard{.time_step = 0.05});
    const ReachProblem<Set> sets{.initial_set = R0, .input_set = U, .t_final = 1};
    const Tensor ends = last(aux_system().simulate_random(sets, 50));
    for (int64_t i = 0; i < 50; ++i) {
        check(R.time_point.back().contains(ends.slice(0, i, i + 1).squeeze(0), "exact", 1e-9),
              "a random end is inside");
    }
    check(close(ends, last(aux_system().simulate_random(sets, 50))), "reproducible");
    // errors
    SimulationProblem wrong = p;
    wrong.parameter = vec({1.0, 1.0});
    check(test::raises([&] { aux_system().simulate(wrong); }, Error::dimension_mismatch) &&
              test::raises(
                  [&] {
                      aux_system().simulate_random(
                          ReachProblem<Set>{.initial_set = R0, .t_final = 1}, 3);
                  },
                  Error::dimension_mismatch),
          "refused: parameters that do not fit, no inputs");
    // the same without the checks
    ChecksScope off(false);
    check(close(last(aux_system().simulate(same)), last(S)), "valid with checks off");
    return test::finish("lin_param_sys simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

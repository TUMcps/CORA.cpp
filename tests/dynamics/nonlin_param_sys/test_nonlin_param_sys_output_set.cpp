// test_nonlin_param_sys_output_set - the outputs of the reachable sets
//
//   HAND       without an output equation the states are the outputs
//   STATED PROPERTY  y = p x + u holds for every state, input and parameter, both tensor orders
//   ERROR      no parameter set, an input set of another dimension

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@contDynamics/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "param_systems.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::Rng;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // states [1, 2], inputs [-0.1, 0.1], parameters [2, 3]
    ReachSet<> R;
    R.time_point = {Zonotope(vec({1.5}), Tensor({{0.5}}))};
    const ReachProblem<> problem{.input_set = Zonotope(vec({0.0}), Tensor({{0.1}})),
                                 .parameter_set = Interval(vec({2.0}), vec({3.0}))};
    check(close(test::decay().output_set(R, problem).time_point[0].interval().sup(), {2.0}),
          "without an output equation: the states");
    const auto f = [](const test::Exprs &x, const test::Exprs &, const test::Exprs &) {
        return test::Exprs{-x[0]};
    };
    const auto g = [](const test::Exprs &x, const test::Exprs &u, const test::Exprs &p) {
        return test::Exprs{p[0] * x[0] + u[0]};
    };
    const NonlinParamSys sys(f, 1, 1, 1, g, 1);
    Rng rng(4);
    for (const int order : {2, 3}) {
        const Zonotope Y = sys.output_set(R, problem, {.tensor_order_output = order}).time_point[0];
        for (int k = 0; k < 40; ++k) {
            const std::vector<double> r = rng.uniform(3, 0.0, 1.0);
            check(Y.contains(vec({(2 + r[0]) * (1 + r[1]) + 0.2 * r[2] - 0.1}), "exact", 1e-9),
                  "an output is inside");
        }
        // the exact range is [1.9, 6.1]; the bilinear term is centered
        check(Y.interval().ball_radius().item() < 2.4, "the set is narrow");
    }
    check(test::raises([&] { sys.output_set(R, {}); }, Error::wrong_value) &&
              test::raises(
                  [&] {
                      sys.output_set(R,
                                     {.input_set = Zonotope(vec({0.0, 0.0}), Tensor({{0.1, 0.0}})),
                                      .parameter_set = problem.parameter_set});
                  },
                  Error::dimension_mismatch),
          "refused: no parameters, two inputs");
    // the same without the checks
    ChecksScope off(false);
    check(sys.output_set(R, problem).time_point.size() == 1, "valid with checks off");
    return test::finish("nonlin_param_sys output_set");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

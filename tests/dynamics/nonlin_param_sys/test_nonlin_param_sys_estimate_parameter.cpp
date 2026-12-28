// test_nonlin_param_sys_estimate_parameter - the parameters that fit trajectories
//
//   HAND       the runs of x' = -p x + u and of a pendulum with two parameters give them back, by
//   the
//              derivatives and more precisely by the predictions
//   ERROR      trajectories without the inputs, a start of another size

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinParamSys/estimateParameter.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "param_systems.h"
#include "testing.h"

#include <cstdint>
#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pendulum x1' = x2, x2' = -p1 sin(x1) - p2 x2.
NonlinParamSys aux_pendulum() {
    return NonlinParamSys(
        [](const test::Exprs &x, const test::Exprs &, const test::Exprs &p) {
            return test::Exprs{x[1], -p[0] * sin(x[0]) - p[1] * x[1]};
        },
        2, 0, 2);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // two runs of the decay with p = 1.7, sampled every 0.05
    const NonlinParamSys sys = test::decay();
    const Trajectory runs =
        sys.at(vec({1.7}))
            .simulate({.initial_state = Tensor({{2.0}, {-1.0}}), .input = vec({0.5}), .t_final = 1},
                      alg::RungeKutta4{.time_step = 0.05});
    const auto steps = int64_t(runs.t().size());
    const Trajectory data(Tensor::ones({2, steps, 1}) * 0.5, runs.x(), std::nullopt, runs.t());
    check(close(sys.estimate_parameter(data), {1.7}, 2e-2), "one step: near the parameter");
    check(close(sys.estimate_parameter(data, {.multi_step = true}), {1.7}, 1e-4),
          "the predictions: closer");
    // the pendulum, from another start of the search
    const Trajectory swing =
        aux_pendulum()
            .at(vec({4.0, 0.3}))
            .simulate({.initial_state = Tensor({{1.0, 0.0}, {0.3, -0.5}}), .t_final = 2},
                      alg::RungeKutta4{.time_step = 0.02});
    check(
        close(aux_pendulum().estimate_parameter(swing, {.multi_step = true, .initial = {2.0, 0.0}}),
              {4.0, 0.3}, 1e-4),
        "two parameters");
    // errors
    check(test::raises([&] { sys.estimate_parameter(swing); }, Error::dimension_mismatch) &&
              test::raises([&] { sys.estimate_parameter(data, {.initial = {1.0, 2.0}}); },
                           Error::dimension_mismatch) &&
              test::raises([&] { sys.estimate_parameter(data, {.max_iterations = 0}); },
                           Error::wrong_value),
          "refused: other states, a wrong start, no iteration");
    // the same without the checks
    ChecksScope off(false);
    check(close(sys.estimate_parameter(data), {1.7}, 2e-2), "valid with checks off");
    return test::finish("nonlin_param_sys estimate_parameter");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

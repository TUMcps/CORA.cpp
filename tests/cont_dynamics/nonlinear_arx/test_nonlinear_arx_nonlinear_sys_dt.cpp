// test_nonlinear_arx_nonlinear_sys_dt - nonlinearARX nonlinearSysDT: it runs as the model
//
// The NonlinearSysDT of CORA's example has p q states and (p + 1) m inputs, and run under the
// stacked inputs of every step it ends in the last window of the model's run; at random windows
// and inputs (fixed seed) its step is the shift and f; the checks off do not change it.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/nonlinearSysDT.m
// PROPERTY: contDynamics/@nonlinearARX/nonlinearSysDT.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/arx_testing.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The last window of the run of the converted system.
Tensor aux_last_window(const NonlinearSysDT &S) {
    const Tensor u = test::arx::nonlinear_inputs();
    std::vector<Tensor> signal;
    for (int64_t k = 2; k < 6; ++k) {
        signal.push_back(u.slice(0, k - 2, k + 1).reshape(Shape{1, 6}));
    }
    const Trajectory run =
        S.simulate({.initial_state = test::arx::nonlinear_y0().reshape(Shape{1, 6}),
                    .t_final = 1.0,
                    .input_signal = signal});
    return run.points_at(run.num_steps() - 1).reshape(Shape{6});
}

/// The conversion runs as the model.
void conversion_runs_as_the_model(const std::string &b) {
    const NonlinearARX sys = test::arx::nonlinear();
    const NonlinearSysDT S = sys.nonlinear_sys_dt();
    check(S.dim() == 6 && S.input_dim() == 6 && S.time_step() == 0.25,
          b + ": p q states, (p + 1) m inputs");
    const Tensor y = sys.simulate(test::arx::nonlinear_y0(), 1.25, test::arx::nonlinear_inputs())
                         .y()
                         ->reshape(Shape{6, 3});
    check(test::close(aux_last_window(S), y.slice(0, 4, 6).reshape(Shape{6}), 1e-12),
          b + ": the last window");
    const Tensor on = aux_last_window(S);
    ChecksScope off(false);
    check(test::close(aux_last_window(sys.nonlinear_sys_dt()), on, 0), b + ": the checks off");
}

/// The step at random points.
void the_step_at_random_points(const std::string &b) {
    const NonlinearARX sys = test::arx::nonlinear();
    Rng rng(4);
    const Tensor x = Zonotope(Tensor::zeros({6}), Tensor::eye(6)).rand_point(20, rng);
    const Tensor u = Zonotope(Tensor::zeros({6}), Tensor::eye(6)).rand_point(20, rng);
    // the window without its oldest output, then the next output
    const Tensor expected = Tensor::concat({x.slice(1, 3, 6), sys.next_output(x, u)}, 1);
    check(test::close(sys.nonlinear_sys_dt().next_state(x, u), expected, 1e-14),
          b + ": the step is the shift and f");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        conversion_runs_as_the_model(b);
        the_step_at_random_points(b);
    });
    return test::finish("nonlinearARX nonlinearSysDT");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

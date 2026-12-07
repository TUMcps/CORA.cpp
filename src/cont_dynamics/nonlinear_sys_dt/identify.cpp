// identify - a nonlinear discrete-time system fit to trajectories, as CORA's identify
//
// The trajectories are resampled at the sampling time (CORA's uniformTimeStepSize); the model is
// x+ = Theta phi(x, u) with the templates of basis. "dmd" (alg::Dmd) takes the candidate Theta of
// every rank of the dynamic mode decomposition of the templates whose simulation fits best [1];
// "opt" (alg::SimulationFit) refines it by Levenberg-Marquardt through the simulation; "sparse"
// (alg::Sparse) finds the support by the thresholded least squares of SINDy [2]; "nested"
// (alg::Nested) fits per state the best of 36 nested templates (no basis).
//
// Syntax:
//           sys = NonlinearSysDT::identify(T);
//           sys = NonlinearSysDT::identify(trajectories, alg::Sparse{});
//           sys = NonlinearSysDT::identify(trajectories, alg::Sparse{}, {.kind = "quad"});
//           sys = NonlinearSysDT::identify(trajectories, alg::Sparse{}, {.kind = "quad"}, 0.1);
//
// Inputs:
//           trajectories - states x (and inputs u) of one realization each
//           alg - the algorithm, basis - the templates, time_step - default: the mean step
//
// Outputs:
//           sys - the system x+ = Theta phi(x, u)
//
// See also: NonlinearSys::identify, LinearSysDT::identify
//
// References:
//    [1] J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
//        Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.
//    [2] S. L. Brunton, J. L. Proctor, J. N. Kutz. "Discovering governing equations from data by
//        sparse identification of nonlinear dynamical systems", PNAS 113(15), 2016, pp. 3932-3937.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv_identify.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cmath>
#include <optional>
#include <string>
#include <variant>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSysDT::identify are wrong.
void aux_check_inputs(const std::optional<double> &time_step, const Trajectory &trajectories,
                      const alg::NonlinearIdentify &alg, const IdentifyBasis &basis) {
    std::visit([](const auto &a) { a.validate(); }, alg);
    basis.validate();
    if (!(!time_step || (*time_step > 0 && std::isfinite(*time_step)))) {
        CORA_FAIL(Error::wrong_value, std::string("identify: time_step must be positive"));
    }
    if (!(trajectories.x() && trajectories.num_steps() >= 2)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("identify: needs states at two or more time points"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearSysDT NonlinearSysDT::identify(const Trajectory &trajectories,
                                        const alg::NonlinearIdentify &alg,
                                        const IdentifyBasis &basis,
                                        std::optional<double> time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_step, trajectories, alg, basis);
    }

    // 1. the trajectories resampled to a uniform time step
    const Trajectory T = trajectories.uniform_time_step(time_step);
    // 2. their states and inputs
    const PrivData data = priv_data(T, false);
    // 3. the data points: the states against the next states
    const DataPoints points = T.data_points(false);
    // 4. the dynamics fitted to them
    const InputDynamics f = priv_identify(alg, basis, points.x, points.u, points.x_next,
                                          PrivModel::discrete, T.time_step(), 0, data);
    // 5. the model
    return NonlinearSysDT(f, data.x.shape()[2], data.u ? data.u->shape()[2] : 0, T.time_step());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

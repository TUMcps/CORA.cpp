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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv_identify.h"
#include "cora/global/error.h"

#include <cmath>
#include <variant>

namespace cora {


// ===========================================  MAIN  =========================================== //

NonlinearSysDT NonlinearSysDT::identify(const Trajectory &trajectories,
                                        const alg::NonlinearIdentify &alg,
                                        const IdentifyBasis &basis,
                                        std::optional<double> time_step) {
    detail::Entry entry;
    if (entry.check()) {
        std::visit([](const auto &a) { a.validate(); }, alg);
        basis.validate();
    }
    CORA_CHECK(!time_step || (*time_step > 0 && std::isfinite(*time_step)), Error::wrong_value,
               [] { return std::string("identify: time_step must be positive"); });
    CORA_CHECK(trajectories.x() && trajectories.num_steps() >= 2, Error::wrong_value,
               [] { return std::string("identify: needs states at two or more time points"); });
    // the data points of the resampled trajectories against the next states
    const Trajectory T = trajectories.uniform_time_step(time_step);
    const PrivData data = priv_data(T, false);
    const DataPoints points = T.data_points(false);
    const InputDynamics f = priv_identify(alg, basis, points.x, points.u, points.x_next,
                                          PrivModel::discrete, T.time_step(), 0, data);
    return NonlinearSysDT(f, data.x.shape()[2], data.u ? data.u->shape()[2] : 0, T.time_step());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// identify - a discrete-time nonlinear system fit to measured trajectories
//
// The trajectories are resampled to the sampling time; the model is x+ = Theta phi(x, u) with the
// templates phi of basis, and Theta is fit to the pairs of a state and the next one. The algorithm
// alg chooses Theta:
//           alg::Dmd [1]         the dynamic mode decomposition candidate that simulates best
//           alg::SimulationFit   Levenberg-Marquardt on the simulation error
//           alg::Sparse [2]      the support by thresholded least squares
//           alg::Nested          per state the best of 36 nested templates, no basis
//
// Raises Error::wrong_value if the trajectories hold no states or fewer than two time points, if
// time_step is not positive, or an option or basis.kind is out of range.
//
// Syntax:
//           sys = NonlinearSysDT::identify(trajectories);
//           sys = NonlinearSysDT::identify(trajectories, alg);
//           sys = NonlinearSysDT::identify(trajectories, alg, basis);
//           sys = NonlinearSysDT::identify(trajectories, alg, basis, time_step);
//           sys = NonlinearSysDT::identify(trajectories, custom);
//           sys = NonlinearSysDT::identify(trajectories, custom, basis);
//           sys = NonlinearSysDT::identify(trajectories, custom, basis, time_step);
//           sys = NonlinearSysDT::identify(trajectories, name);
//           sys = NonlinearSysDT::identify(trajectories, name, basis);
//           sys = NonlinearSysDT::identify(trajectories, name, basis, time_step);
//           sys = NonlinearSysDT::identify(trajectories, name, basis, time_step, options);
//
// Inputs:
//           trajectories - the measured states x (and inputs u), one or more realizations
//           alg - the algorithm: alg::Dmd (default), alg::SimulationFit, alg::Sparse or
//             alg::Nested; optional
//           basis - the templates phi: kind "quad", "cubic", "trig" (default) or "all",
//             input_affine (default true), or phi, the user's own functions; optional
//           time_step - the sampling time of the model; optional, default: the mean step of the
//             trajectories
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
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
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv_identify.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/nonlinear_identify.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cmath>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSysDT::identify are wrong.
template <class Alg>
void aux_check_inputs(const std::optional<double> &time_step, const Trajectory &trajectories,
                      const Alg &alg, const IdentifyBasis &basis) {
    validate_options(alg);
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
    const InputVectorField f = priv_identify(alg, basis, points.x, points.u, points.x_next,
                                             PrivModel::discrete, T.time_step(), 0, data);
    // 5. the model
    return NonlinearSysDT(f, data.x.shape()[2], data.u ? data.u->shape()[2] : 0, T.time_step());
}


// An algorithm of one's own -----------------------------------------------------------------------

NonlinearSysDT NonlinearSysDT::identify(
    const Trajectory &trajectories,
    const alg::Algorithm<NonlinearSysDT(const Trajectory &, const IdentifyBasis &,
                                        std::optional<double>)> &alg,
    const IdentifyBasis &basis, std::optional<double> time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_step, trajectories, alg, basis);
    }

    // 1. the fit, computed by the algorithm of the user
    return alg.run(trajectories, basis, time_step);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// identify - a nonlinear system fit to measured trajectories
//
// The model is x' = Theta phi(x, u) with the template functions phi of basis, fit to the
// derivatives of the data: central differences at the measured times. The algorithm alg chooses
// Theta:
//           alg::Dmd [1]         the least-squares fit of the derivative, the rank by simulation
//           alg::Sparse [2]      the support of Theta by thresholded least squares
//           alg::SimulationFit   Levenberg-Marquardt on the simulation error, from the fit of Dmd
//           alg::Nested          per state the best of 36 nested templates
//
// The candidates of "dmd" and "sparse" are ranked by simulating each one by the classical
// Runge-Kutta method with the mean time step of the data; "opt" refines the best one through that
// simulation.
//
// Raises Error::wrong_value if the trajectories hold no states or fewer than two time points, or
// basis.kind is none of the four values.
//
// Syntax:
//           sys = NonlinearSys::identify(trajectories);
//           sys = NonlinearSys::identify(trajectories, alg);
//           sys = NonlinearSys::identify(trajectories, alg, basis);
//           sys = NonlinearSys::identify(trajectories, custom);
//           sys = NonlinearSys::identify(trajectories, custom, basis);
//           sys = NonlinearSys::identify(trajectories, name);
//           sys = NonlinearSys::identify(trajectories, name, basis);
//           sys = NonlinearSys::identify(trajectories, name, basis, options);
//
// Inputs:
//           trajectories - the measured states x (and inputs u) and times of one or more
//             realizations
//           alg - the algorithm: alg::Dmd (default), alg::SimulationFit, alg::Sparse or
//             alg::Nested; optional
//           basis - the templates phi: kind "quad", "cubic", "trig" (default) or "all",
//             input_affine (default true), or phi, the user's own functions; optional
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           sys - the system x' = Theta phi(x, u)
//
// See also: NonlinearSysDT::identify, LinearSys::identify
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
// CORA: contDynamics/@nonlinearSys/identify.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifyDMD.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifyOpt.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifySparse.m
// CORA: contDynamics/@nonlinearSys/private/priv_identifyNested.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv_identify.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/nonlinear_identify.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::identify are wrong.
template <class Alg>
void aux_check_inputs(const Trajectory &trajectories, const Alg &alg, const IdentifyBasis &basis) {
    validate_options(alg);
    basis.validate();
    if (!(trajectories.x() && trajectories.num_steps() >= 2 && !trajectories.t().empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("identify: needs states and times at two or more points"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearSys NonlinearSys::identify(const Trajectory &trajectories,
                                    const alg::NonlinearIdentify &alg, const IdentifyBasis &basis) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectories, alg, basis);
    }

    // 1. the derivatives from the data as measured
    const DataPoints points = trajectories.data_points(true);
    // 2. the runs on a uniform grid
    const Trajectory T = trajectories.uniform_time_step();
    // 3. their states and inputs
    const PrivData data = priv_data(T, false);
    // 4. the dynamics fitted to them
    const InputVectorField f = priv_identify(alg, basis, points.x, points.u, points.dx,
                                             PrivModel::continuous, T.time_step(), 0, data);
    // 5. the model
    return NonlinearSys(f, data.x.shape()[2], data.u ? data.u->shape()[2] : 0);
}


// An algorithm of one's own -----------------------------------------------------------------------

NonlinearSys NonlinearSys::identify(
    const Trajectory &trajectories,
    const alg::Algorithm<NonlinearSys(const Trajectory &, const IdentifyBasis &)> &alg,
    const IdentifyBasis &basis) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectories, alg, basis);
    }

    // 1. the fit, computed by the algorithm of the user
    return alg.run(trajectories, basis);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

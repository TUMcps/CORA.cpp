// identify - a nonlinear ARX model fit to measured trajectories
//
// The equation is y(k) = Theta phi(window, u(k-p..k)) with the templates of basis on the window of
// the p past outputs and the p + 1 latest inputs, fit by the algorithms of
// NonlinearSysDT::identify:
//           alg::Dmd [1]              the dynamic mode decomposition candidate that simulates best
//           alg::SimulationFit        Levenberg-Marquardt through the simulation
//           alg::Sparse [1]           the support by thresholded least squares
//           alg::Nested               the 36 nested templates per output
// The outputs of the trajectories are used, their states if there are none.
//
// Raises Error::wrong_value if order < 1, time_step is not positive, or an option or basis.kind is
// out of range.
//
// Syntax:
//           sys = NonlinearARX::identify(trajectories);
//           sys = NonlinearARX::identify(trajectories, alg);
//           sys = NonlinearARX::identify(trajectories, alg, order);
//           sys = NonlinearARX::identify(trajectories, alg, order, basis);
//           sys = NonlinearARX::identify(trajectories, alg, order, basis, time_step);
//           sys = NonlinearARX::identify(trajectories, custom);
//           sys = NonlinearARX::identify(trajectories, custom, order);
//           sys = NonlinearARX::identify(trajectories, custom, order, basis);
//           sys = NonlinearARX::identify(trajectories, custom, order, basis, time_step);
//           sys = NonlinearARX::identify(trajectories, name);
//           sys = NonlinearARX::identify(trajectories, name, order);
//           sys = NonlinearARX::identify(trajectories, name, order, basis);
//           sys = NonlinearARX::identify(trajectories, name, order, basis, time_step);
//           sys = NonlinearARX::identify(trajectories, name, order, basis, time_step, options);
//
// Inputs:
//           trajectories - the measured inputs u and outputs y (or states x), one or more
//             realizations
//           alg - the algorithm: alg::Dmd (default), alg::SimulationFit, alg::Sparse or
//             alg::Nested; optional
//           order - the order p of the model, at least 1 (optional, default 2)
//           basis - the templates phi: kind "quad", "cubic", "trig" (default) or "all",
//             input_affine (default true), or phi, the user's own functions; optional
//           time_step - the sampling time of the model; optional, default: the mean step of the
//             trajectories
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           sys - the model of order p
//
// See also: NonlinearSysDT::identify, LinearARX::identify
//
// References:
//    [1] S. L. Brunton, J. L. Proctor, J. N. Kutz. "Discovering governing equations from data by
//        sparse identification of nonlinear dynamical systems", PNAS 113(15), 2016, pp. 3932-3937.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/nonlinear_sys_dt/private/priv_identify.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/nonlinear_identify.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearARX::identify are wrong.
template <class Alg>
void aux_check_inputs(int64_t order, const std::optional<double> &time_step, const Alg &alg,
                      const IdentifyBasis &basis) {
    validate_options(alg);
    basis.validate();
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("identify: the order p must be >= 1"));
    }
    if (!(!time_step || (*time_step > 0 && std::isfinite(*time_step)))) {
        CORA_FAIL(Error::wrong_value, std::string("identify: time_step must be positive"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearARX NonlinearARX::identify(const Trajectory &trajectories,
                                    const alg::NonlinearIdentify &alg, int64_t order,
                                    const IdentifyBasis &basis, std::optional<double> time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order, time_step, alg, basis);
    }

    // 1. a uniform time step
    const Trajectory T = trajectories.uniform_time_step(time_step);
    // 2. the states and inputs of the trajectories
    const PrivData data = priv_data(T, true);
    // 3. the order, the number of outputs and of inputs
    const int64_t p = order, q = data.x.shape()[2], m = data.u ? data.u->shape()[2] : 0;
    // 4. the windows of outputs and inputs against the output that follows
    const ArxPoints points = priv_arx_points(data.x, data.u, p);
    // 5. the dynamics fitted to them
    const InputVectorField f = priv_identify(alg, basis, points.windows, points.inputs, points.next,
                                             PrivModel::arx, T.time_step(), p, data);
    // 6. the model
    return NonlinearARX(f, q, m, p, T.time_step());
}


// An algorithm of one's own -----------------------------------------------------------------------

NonlinearARX NonlinearARX::identify(
    const Trajectory &trajectories,
    const alg::Algorithm<NonlinearARX(const Trajectory &, int64_t, const IdentifyBasis &,
                                      std::optional<double>)> &alg,
    int64_t order, const IdentifyBasis &basis, std::optional<double> time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order, time_step, alg, basis);
    }

    // 1. the fit, computed by the algorithm of the user
    return alg.run(trajectories, order, basis, time_step);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

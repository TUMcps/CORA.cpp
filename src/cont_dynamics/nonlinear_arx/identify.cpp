// identify - a nonlinear ARX model fit to trajectories, as CORA's nonlinearARX.identify
//
// CORA identifies the equation by genetic programming (GPTIPS, a third-party toolbox), optionally
// with a conformance cost. Here the equation is y(k) = Theta phi(window, u(k-p..k)) with the
// templates of basis on the window of the p past outputs (the states of phi) and the p + 1 latest
// inputs, fit by the algorithms of NonlinearSysDT::identify: "dmd" ranks the candidates of the
// dynamic mode decomposition by the simulation from the first p outputs, "opt" refines one through
// that simulation, "sparse" is SINDy's thresholded least squares [1], "nested" the 36 nested
// templates per output. The outputs of the trajectories are used, their states if there are none.
//
// Syntax:
//           sys = NonlinearARX::identify(T);
//           sys = NonlinearARX::identify(trajectories, alg::Dmd{});
//           sys = NonlinearARX::identify(trajectories, alg::Dmd{}, 2);
//           sys = NonlinearARX::identify(trajectories, alg::Dmd{}, 2, {.kind = "quad"});
//           sys = NonlinearARX::identify(trajectories, alg::Dmd{}, 2, {.kind = "quad"}, time_step);
//
// Inputs:
//           trajectories - inputs u and outputs y (or states x), alg, order - p, basis, time_step
//           time_step - a number; optional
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
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/nonlinear_sys_dt/private/priv_identify.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearARX::identify are wrong.
void aux_check_inputs(int64_t order, const std::optional<double> &time_step,
                      const alg::NonlinearIdentify &alg, const IdentifyBasis &basis) {
    std::visit([](const auto &a) { a.validate(); }, alg);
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
    const InputDynamics f = priv_identify(alg, basis, points.windows, points.inputs, points.next,
                                          PrivModel::arx, T.time_step(), p, data);
    // 6. the model
    return NonlinearARX(f, q, m, p, T.time_step());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

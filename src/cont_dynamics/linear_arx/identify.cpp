// identify - a linear ARX model fit to trajectories, as CORA's linearARX.identify
//
// The outputs of the trajectories (their states if they have no outputs) are resampled at the
// sampling time; every time point k >= p gives a data point, the window of the p past outputs and
// the p + 1 latest inputs against y(k). "dmd" (alg::Dmd) takes the candidate of every rank of their
// dynamic mode decomposition whose simulation from the first p outputs fits best [1]; "opt"
// (alg::SimulationFit) refines it by Levenberg-Marquardt through the simulation, where CORA's
// fmincon starts at zero (docs/cora-differences.md).
//
// Syntax:
//           sys = LinearARX::identify(trajectories, alg::Dmd{});
//           sys = LinearARX::identify(trajectories, alg::Dmd{}, 2);
//           sys = LinearARX::identify(trajectories, alg::Dmd{}, 2, time_step);
//
// Inputs:
//           trajectories - inputs u and outputs y (or states x), alg - the algorithm
//           order - p, time_step - default: the mean step of the data
//           time_step - a number; optional
//
// Outputs:
//           sys - the model of order p
//
// See also: LinearSysDT::identify, NonlinearARX::identify
//
// References:
//    [1] J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
//        Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Laura Luetzow
// CORA: contDynamics/@linearARX/identify.m
// CORA: contDynamics/@linearARX/private/priv_identifyDMD.m
// CORA: contDynamics/@linearARX/private/priv_identifyOpt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cont_dynamics/nonlinear_sys_dt/private/priv_identify.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The coefficients theta (q, p q + (p + 1) m) of the model: the windows of outputs and inputs
/// against the output that follows, as the best of the candidates, refined by a simulation fit.
Tensor aux_coefficients(const PrivData &data, const std::vector<Tensor> &rows, int64_t p, int64_t q,
                        int64_t m, const alg::LinearIdentify &alg) {
    // the identity templates [window; inputs]: the coefficients are the matrices of the lags
    const Templates phi(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            std::vector<Expr> z = x;
            z.insert(z.end(), u.begin(), u.end());
            return z;
        },
        p * q, (p + 1) * m);
    const Tensor candidates =
        priv_dmd_candidates_of(Tensor::concat({rows[0], rows[1]}, 1), rows[2]);
    const PrivRun run{PrivModel::arx, phi, 0, p};
    const int64_t best = priv_best(priv_run_errors(candidates, run, data));
    Tensor theta = candidates.slice(0, best, best + 1).squeeze(0);
    if (const auto *fit = std::get_if<alg::SimulationFit>(&alg)) {
        theta = priv_run_fit(theta, run, data, fit->max_iterations);
    }
    return theta;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearARX::identify are wrong.
void aux_check_inputs(int64_t order, const std::optional<double> &time_step,
                      const Trajectory &trajectories, const alg::LinearIdentify &alg) {
    std::visit([](const auto &a) { a.validate(); }, alg);
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("identify: the order p must be >= 1"));
    }
    if (!(!time_step || (*time_step > 0 && std::isfinite(*time_step)))) {
        CORA_FAIL(Error::wrong_value, std::string("identify: time_step must be positive"));
    }
    if (!(trajectories.u() && trajectories.u()->shape()[2] > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("identify: a linear ARX model needs inputs"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearARX LinearARX::identify(const Trajectory &trajectories, const alg::LinearIdentify &alg,
                              int64_t order, std::optional<double> time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order, time_step, trajectories, alg);
    }

    // 1. a uniform time step
    const Trajectory T = trajectories.uniform_time_step(time_step);
    // 2. the states and inputs of the trajectories
    const PrivData data = priv_data(T, true);
    // 3. the order, the number of outputs and of inputs
    const int64_t p = order, q = data.x.shape()[2], m = data.u->shape()[2];
    // 4. the data points: the windows of outputs and inputs against the output that follows
    const ArxPoints points = priv_arx_points(data.x, data.u, p);
    // 5. those without NaNs
    const std::vector<Tensor> rows = priv_finite_rows({points.windows, points.inputs, points.next});
    // 6. the coefficients of the model
    const Tensor theta = aux_coefficients(data, rows, p, q, m, alg);
    // 7. the blocks of the window (oldest first) are A_p .. A_1
    const Tensor A = theta.slice(1, 0, p * q).reshape(Shape{q, p, q}).permute_dims({1, 0, 2});
    // 8. those of the inputs B_p .. B_0
    const Tensor B = theta.slice(1, p * q, p * q + (p + 1) * m)
                         .reshape(Shape{q, p + 1, m})
                         .permute_dims({1, 0, 2});
    // 9. the model: the matrices of the lags newest first
    return LinearARX(A.flip(0), B.flip(0), T.time_step());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

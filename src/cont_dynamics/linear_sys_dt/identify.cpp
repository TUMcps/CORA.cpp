// identify - a discrete-time linear system fit to trajectories, as CORA's linearSysDT.identify
//
// The trajectories are resampled at the sampling time (CORA's uniformTimeStepSize), then fit:
// "dmd" (alg::Dmd) takes the candidate [A c B] of every rank of the dynamic mode decomposition
// whose simulation has the least error [1]; "opt" (alg::SimulationFit) minimizes the squared error
// of the simulated states by Levenberg-Marquardt with the exact Jacobian, started at that
// candidate, where CORA's fmincon starts at zero (docs/cora-differences.md).
//
// Syntax:
//           sys = LinearSysDT::identify(T, alg::Dmd{});
//           sys = LinearSysDT::identify(T, alg::SimulationFit{}, 0.1);
//
// Inputs:
//           trajectories - states x (and inputs u) of one realization each
//           alg - alg::Dmd or alg::SimulationFit, time_step - default: the mean step of the data
//
// Outputs:
//           sys - the system x(k+1) = A x + B u + c with y = x
//
// See also: LinearSys::identify
//
// References:
//    [1] J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
//        Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/global/error.h"

#include <cmath>
#include <variant>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::identify are wrong.
void aux_check_inputs(const Trajectory &trajectories, const std::optional<double> &time_step) {
    if (!(trajectories.x() && trajectories.num_steps() >= 2))
        CORA_FAIL(Error::wrong_value,
                  std::string("identify: needs states at two or more time points"));
    if (!(!time_step || (*time_step > 0 && std::isfinite(*time_step))))
        CORA_FAIL(Error::wrong_value, std::string("identify: time_step must be positive"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearSysDT LinearSysDT::identify(const Trajectory &trajectories, const alg::LinearIdentify &alg,
                                  std::optional<double> time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) std::visit([](const auto &a) { a.validate(); }, alg);

    if (checks.on()) aux_check_inputs(trajectories, time_step);

    const Trajectory T = trajectories.uniform_time_step(time_step);
    const DataPoints points = T.data_points(false);
    const Tensor candidates = priv_dmd_candidates(points.x, points.x_next, points.u);
    // the first candidate of least error, as CORA's strict comparison picks it
    const std::vector<double> errors = priv_simulation_error(candidates, T).data();
    int64_t best = 0;
    for (std::size_t i = 1; i < errors.size(); ++i)
        if (errors[i] < errors[std::size_t(best)]) best = int64_t(i);
    Tensor M = candidates.slice(0, best, best + 1).squeeze(0);
    const int64_t n = M.shape()[0], q = M.shape()[1];
    if (const auto *fit = std::get_if<alg::SimulationFit>(&alg)) {
        // in discrete time the parameters are the matrices: dM is the unit tensor
        const Tensor unit = M.eye_like(n * q).reshape(Shape{n * q, n, q});
        M = priv_simulation_fit(M, T, fit->max_iterations,
                                [&](const Tensor &theta) { return Discretized{theta, unit}; });
    }
    const std::optional<Tensor> B =
        q > n + 1 ? std::optional<Tensor>(M.slice(1, n + 1, q)) : std::nullopt;
    return LinearSysDT(M.slice(1, 0, n), B, M.slice(1, n, n + 1).squeeze(1), std::nullopt,
                       std::nullopt, std::nullopt, std::nullopt, std::nullopt, T.time_step());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

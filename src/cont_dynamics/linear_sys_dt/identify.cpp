// identify - a discrete-time linear system fitted to trajectories
//
//           x(k+1) = A x(k) + B u(k) + c,   y = x
//
// The trajectories are resampled at the sampling time, then fit: alg::Dmd takes the candidate [A c
// B] of every rank of the dynamic mode decomposition whose simulation has the least error [1];
// alg::SimulationFit minimizes the squared error of the simulated states by Levenberg-Marquardt
// with the exact Jacobian, started at that candidate (docs/cora-differences.md). Raises
// Error::wrong_value if the states have fewer than two time points, time_step is not positive, or
// an option is invalid.
//
// Syntax:
//           LinearSysDT sys = LinearSysDT::identify(trajectories, alg);
//           LinearSysDT sys = LinearSysDT::identify(trajectories, alg, time_step);
//           LinearSysDT sys = LinearSysDT::identify(trajectories, custom, time_step);
//           LinearSysDT sys = LinearSysDT::identify(trajectories, name);
//           LinearSysDT sys = LinearSysDT::identify(trajectories, name, time_step);
//           LinearSysDT sys = LinearSysDT::identify(trajectories, name, time_step, options);
//
// Inputs:
//           trajectories - the trajectories with states x (and inputs u), one realization each
//           alg - the algorithm:
//             alg::Dmd            the best candidate of the dynamic mode decomposition (no options)
//             alg::SimulationFit  Levenberg-Marquardt fit of the simulated states (max_iterations)
//           time_step - the sampling time of the system, positive; optional, default: the mean step
//             of the data
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           sys - the system: A is (n, n), B is (n, m) if there are inputs, c is (n); there is no C
//
// See also: LinearSys::identify
//
// References:
//    [1] J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
//        Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/linear_identify.h"
#include "cora/cont_dynamics/algorithms/simulation_fit.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The matrix [A, c, B] (n, q) of the model: the best candidate of the data points by the error of
/// the simulation (the first of least error), refined by a
/// simulation fit.
Tensor aux_fit_matrix(const Trajectory &T, const DataPoints &points,
                      const alg::LinearIdentify &alg) {
    const Tensor candidates = priv_dmd_candidates(points.x, points.x_next, points.u);
    const std::vector<double> errors = priv_simulation_error(candidates, T).data();
    int64_t best = 0;
    for (std::size_t i = 1; i < errors.size(); ++i) {
        if (errors[i] < errors[std::size_t(best)]) {
            best = int64_t(i);
        }
    }
    Tensor M = candidates.slice(0, best, best + 1).squeeze(0);
    const int64_t n = M.shape()[0], q = M.shape()[1];
    if (const auto *fit = std::get_if<alg::SimulationFit>(&alg)) {
        // in discrete time the parameters are the matrices: dM is the unit tensor
        const Tensor unit = M.eye_like(n * q).reshape(Shape{n * q, n, q});
        M = priv_simulation_fit(M, T, fit->max_iterations,
                                [&](const Tensor &theta) { return Discretized{theta, unit}; });
    }
    return M;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::identify are wrong.
template <class Alg>
void aux_check_inputs(const Trajectory &trajectories, const std::optional<double> &time_step,
                      const Alg &alg) {
    validate_options(alg);
    if (!(trajectories.x() && trajectories.num_steps() >= 2)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("identify: needs states at two or more time points"));
    }
    if (!(!time_step || (*time_step > 0 && std::isfinite(*time_step)))) {
        CORA_FAIL(Error::wrong_value, std::string("identify: time_step must be positive"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearSysDT LinearSysDT::identify(const Trajectory &trajectories, const alg::LinearIdentify &alg,
                                  std::optional<double> time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectories, time_step, alg);
    }

    // 1. a uniform time step
    const Trajectory T = trajectories.uniform_time_step(time_step);
    // 2. the data points: the states against the next states
    const DataPoints points = T.data_points(false);
    // 3. the matrix of the model
    const Tensor M = aux_fit_matrix(T, points, alg);
    // 4. the states and the extra columns of the inputs
    const int64_t n = M.shape()[0], q = M.shape()[1];
    // 5. the input matrix B, if there are inputs
    const std::optional<Tensor> B =
        q > n + 1 ? std::optional<Tensor>(M.slice(1, n + 1, q)) : std::nullopt;
    // 6. the model: the state matrix, B and the constant column
    return LinearSysDT(M.slice(1, 0, n), B, M.slice(1, n, n + 1).squeeze(1), std::nullopt,
                       std::nullopt, std::nullopt, std::nullopt, std::nullopt, T.time_step());
}


// An algorithm of one's own -----------------------------------------------------------------------

LinearSysDT LinearSysDT::identify(
    const Trajectory &trajectories,
    const alg::Algorithm<LinearSysDT(const Trajectory &, std::optional<double>)> &alg,
    std::optional<double> time_step) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectories, time_step, alg);
    }

    // 1. the fit, computed by the algorithm of the user
    return alg.run(trajectories, time_step);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

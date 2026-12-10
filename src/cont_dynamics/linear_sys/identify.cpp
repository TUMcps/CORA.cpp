// identify - a linear system x' = A x + B u + c fitted to trajectories
//
//           x' = A x + B u + c
//
// The derivatives are estimated by central differences at the measured times. The candidate [A c B]
// is chosen by the error of its simulation on the data resampled at its mean time step; the
// candidates are simulated exactly, each discretized by one matrix exponential of [A c B; 0].
// alg::Dmd takes the candidate of every rank of the dynamic mode decomposition of the derivatives
// [1] with the least error. alg::SimulationFit starts at that candidate and minimizes the squared
// error of the simulated states by Levenberg-Marquardt, the Jacobian of the exponential from Van
// Loan's block formula (docs/cora-differences.md). The system has no constant input, so c is
// returned apart. Raises Error::wrong_value if the trajectories have no states or times, or fewer
// than two time points, or an option of alg is invalid.
//
// Syntax:
//           LinearFit fit = LinearSys::identify(trajectories, alg::Dmd{});
//           LinearFit fit = LinearSys::identify(trajectories, alg::SimulationFit{});
//           LinearFit fit = LinearSys::identify(trajectories, custom);
//           LinearFit fit = LinearSys::identify(trajectories, name);
//           LinearFit fit = LinearSys::identify(trajectories, name, options);
//
// Inputs:
//           trajectories - the trajectories with their times and states x, and the inputs u if the
//             system has them
//           alg - the algorithm:
//             alg::Dmd            the best candidate of the dynamic mode decomposition (no options)
//             alg::SimulationFit  Levenberg-Marquardt fit of the simulated states, started at that
//                                 candidate (max_iterations, default 100)
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           fit.sys - the system x' = A x + B u (no B if the data has no inputs)
//           fit.c - the constant offset c (n)
//
// See also: LinearSysDT::identify, linear_sys_dt
//
// References:
//    [1] J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
//        Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSys/identify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/linear_identify.h"
#include "cora/cont_dynamics/algorithms/simulation_fit.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The parameters [A c B] (..., n, q) as the square (..., q, q) [A c B; 0] times dt.
Tensor aux_square(const Tensor &theta, double dt) {
    std::vector<int64_t> shape = theta.shape();
    const int64_t n = shape[shape.size() - 2], q = shape.back();
    shape[shape.size() - 2] = q - n;
    return Tensor::concat({theta, theta.zeros_like(Shape(shape))}, -2) * dt;
}

/// The discrete-time [A_d c_d B_d] of [A c B] and its derivatives by every entry (Van Loan: the
/// upper right block of e^{[X E; 0 X]} is the derivative of e^X along E).
Discretized aux_discretize(const Tensor &theta, double dt) {
    const int64_t n = theta.shape()[0], q = theta.shape()[1], P = n * q;
    const Tensor X = aux_square(theta, dt);
    Discretized d;
    d.M = X.expm().slice(0, 0, n);
    // the directions E_p dt, unit entries of the first n rows, as P blocks [X E; 0 X]
    const Tensor E = aux_square(X.eye_like(P).reshape(Shape{P, n, q}), dt);
    const Tensor Xs = X.expand_dims(0).broadcast_to(Shape{P, q, q});
    const Tensor top = Tensor::concat({Xs, E}, 2);
    const Tensor bottom = Tensor::concat({Xs.zeros_like(), Xs}, 2);
    d.derivative = Tensor::concat({top, bottom}, 1).expm().slice(1, 0, n).slice(2, q, 2 * q);
    return d;
}


/// The matrix [A c B] (n, q) of the model: the best of the candidates of the data by the error of
/// its discretization, the first of least error, refined by a simulation fit.
Tensor aux_fit_matrix(const DataPoints &points, const Trajectory &T,
                      const alg::LinearIdentify &alg) {
    const double dt = T.time_step();
    const Tensor candidates = priv_dmd_candidates(points.x, points.dx, points.u);
    // every candidate discretized and simulated, the first of least error kept
    const int64_t n = candidates.shape()[1];
    const Tensor discrete = aux_square(candidates, dt).expm().slice(1, 0, n);
    const std::vector<double> errors = priv_simulation_error(discrete, T).data();
    int64_t best = 0;
    for (std::size_t i = 1; i < errors.size(); ++i) {
        if (errors[i] < errors[std::size_t(best)]) {
            best = int64_t(i);
        }
    }
    Tensor M = candidates.slice(0, best, best + 1).squeeze(0);
    if (const auto *fit = std::get_if<alg::SimulationFit>(&alg)) {
        M = priv_simulation_fit(M, T, fit->max_iterations,
                                [&](const Tensor &theta) { return aux_discretize(theta, dt); });
    }
    return M;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::identify are wrong.
template <class Alg>
void aux_check_inputs(const Trajectory &trajectories, const Alg &alg) {
    validate_options(alg);
    if (!(trajectories.x() && trajectories.num_steps() >= 2 && !trajectories.t().empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("identify: needs states and times at two or more points"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearFit LinearSys::identify(const Trajectory &trajectories, const alg::LinearIdentify &alg) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectories, alg);
    }

    // 1. the data points as measured
    const DataPoints points = trajectories.data_points(true);
    // 2. the data on a uniform time grid
    const Trajectory T = trajectories.uniform_time_step();
    // 3. the matrix of the model: states, offset and inputs
    const Tensor M = aux_fit_matrix(points, T, alg);
    // 4. the sizes of the states and the columns
    const int64_t n = M.shape()[0], q = M.shape()[1];
    // 5. the state matrix and the offset
    const Tensor A = M.slice(1, 0, n), c = M.slice(1, n, n + 1).squeeze(1);
    // 6. a model without inputs
    if (q == n + 1) {
        return LinearFit{LinearSys(A), c};
    }
    // 7. the model with inputs
    return LinearFit{LinearSys(A, M.slice(1, n + 1, q)), c};
}


// An algorithm of one's own -----------------------------------------------------------------------

LinearFit LinearSys::identify(const Trajectory &trajectories,
                              const alg::Algorithm<LinearFit(const Trajectory &)> &alg) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(trajectories, alg);
    }

    // 1. the fit, computed by the algorithm of the user
    return alg.run(trajectories);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

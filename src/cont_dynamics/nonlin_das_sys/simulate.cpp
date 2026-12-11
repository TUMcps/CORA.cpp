// simulate - a trajectory of a differential-algebraic system by the classical Runge-Kutta method
//
// The system has index 1, so y follows from x by g(x, y, u) = 0. At every stage of the method y is
// solved by Newton's method from the value of the stage before, and the stage's slope is f there;
// every sampling interval of time_step is cut into steps of at most max_step, or, without a
// time_step, every integration step is returned (dense output). The start y is made consistent with
// x0 from the guess.
//
// Raises Error::dimension_mismatch if x0, y_guess or u has another shape; Error::wrong_value if
// t_final is not positive and finite or an option is out of range; Error::not_converged if Newton's
// method does not converge in 100 steps.
//
// Syntax:
//           traj = sys.simulate(x0, y_guess, u, t_final, alg);
//           traj = sys.simulate(x0, y_guess, u, t_final, custom);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x0 - the start state (n)
//           y_guess - a guess of the algebraic variables at the start (p)
//           u - the constant input (m)
//           t_final - the horizon, positive and finite
//           alg - alg::RungeKutta4: time_step is the sampling step, default 0: every integration
//             step; max_step the largest integration step, default 1e-3
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           traj - the trajectory with the states x (n) and the algebraic variables y (p) at the
//             sample times k dt, k = 0..K, K the number of steps that cover t_final
//
// See also: NonlinearSys::simulate, consistent_initial_state

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/nonlinear_simulate.h"
#include "cora/cont_dynamics/algorithms/runge_kutta4.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The states and the algebraic variables at the sample times, as rows (1, n) and (1, p).
struct Run {
    std::vector<Tensor> xs, ys;
};
/// The classical Runge-Kutta method from x0 with the algebraic variables made consistent from
/// y_guess: every sample step in substeps no longer than max_step, y solved at every stage from
/// its last value by `algebraic`, the slope of the states by `slope`.
template <class Slope, class Algebraic>
Run aux_runge_kutta(const Slope &slope, const Algebraic &algebraic, const Tensor &x0,
                    const Tensor &y_guess, double t_final, const alg::RungeKutta4 &options) {
    const SimulationGrid grid = priv_simulation_grid(t_final, options.time_step, options.max_step);
    const double h = grid.h;
    // y is solved at every stage from its last value
    const auto stage = [&](const Tensor &x_, Tensor &y_) {
        y_ = algebraic(x_, y_);
        return slope(x_, y_);
    };
    // the start state with the algebraic variables consistent with it
    Tensor x = x0, y = algebraic(x0, y_guess);
    Run run{{x}, {y}};
    // every sample step in substeps of the classical method
    for (int k = 0; k < grid.steps; ++k) {
        for (int s = 0; s < grid.substeps; ++s) {
            const Tensor k1 = stage(x, y);
            const Tensor k2 = stage(x + k1 * (h / 2), y);
            const Tensor k3 = stage(x + k2 * (h / 2), y);
            const Tensor k4 = stage(x + k3 * h, y);
            x = x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h / 6);
        }
        y = algebraic(x, y);
        run.xs.push_back(x);
        run.ys.push_back(y);
    }
    // one run: the states and the algebraic variables as rows per sample time
    for (Tensor &v : run.xs) {
        v = v.matrix_transpose();
    }
    for (Tensor &v : run.ys) {
        v = v.matrix_transpose();
    }
    return run;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::simulate are wrong.
template <class Alg>
void aux_check_inputs(const NonlinDASys &self, const Tensor &x0, const Tensor &y_guess,
                      const Tensor &u, double t_final, const Alg &alg) {
    if (!(self.input_dim() == 0 ||
          (u.defined() && u.shape() == std::vector<int64_t>({self.input_dim()})))) {
        CORA_FAIL(Error::dimension_mismatch, "simulate: the input must be a vector (" +
                                                 std::to_string(self.input_dim()) + ")");
    }
    self.validate_state("simulate", x0, y_guess);
    if (!(t_final > 0 && t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "simulate: t_final must be positive and finite, got " + std::to_string(t_final));
    }
    validate_options(alg);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory NonlinDASys::simulate(const Tensor &x0, const Tensor &y_guess, const Tensor &u,
                                 double t_final, const alg::NonlinearSimulate &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x0, y_guess, u, t_final, alg);
    }

    // 1. the options of the method
    const alg::RungeKutta4 &options = std::get<alg::RungeKutta4>(alg);
    // 2. the start state as a column: the recursion runs on the columns of CORA
    const Tensor x0_col = x0.defined() ? x0.expand_dims(-1) : x0;
    // 3. the guess of the algebraic variables
    const Tensor y_col = y_guess.defined() ? y_guess.expand_dims(-1) : y_guess;
    // 4. the input
    const Tensor u_col = u.defined() ? u.expand_dims(-1) : u;
    // 5. the algebraic variables of a state: Newton's method from the last value
    const auto algebraic = [&](const Tensor &x, const Tensor &y) {
        return newton_algebraic(x, y, u_col, true);
    };
    // 6. the slope of the states
    const auto slope = [&](const Tensor &x, const Tensor &y) {
        return dynamics_columns(x, y, u_col);
    };
    // 7. the states and algebraic variables at the sample times
    const Run run = aux_runge_kutta(slope, algebraic, x0_col, y_col, t_final, options);
    // 8. the run as a trajectory
    return Trajectory::from_points(
        run.xs, {}, priv_simulation_grid(t_final, options.time_step, options.max_step).output_step,
        run.ys);
}


// An algorithm of one's own -----------------------------------------------------------------------

Trajectory NonlinDASys::simulate(
    const Tensor &x0, const Tensor &y_guess, const Tensor &u, double t_final,
    const alg::Algorithm<Trajectory(const NonlinDASys &, const Tensor &, const Tensor &,
                                    const Tensor &, double)> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x0, y_guess, u, t_final, alg);
    }

    // 1. the trajectory, computed by the algorithm of the user
    return alg.run(*this, x0, y_guess, u, t_final);
}


// The simulation of every system ------------------------------------------------------------------

Trajectory NonlinDASys::simulate_impl(const SimulationProblem & /*problem*/) const {
    // 1. refused: the problem has no guess of the algebraic variables
    CORA_FAIL(Error::not_supported,
              "simulate: a differential-algebraic system needs a guess of the algebraic variables; "
              "use simulate(x0, y_guess, u, t_final, alg)");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

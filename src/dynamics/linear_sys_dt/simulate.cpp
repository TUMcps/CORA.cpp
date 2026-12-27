// simulate - runs of a discrete-time linear system from initial states, for given signals
//
//           x(k+1) = A x(k) + B u(k) + c + E w(k),   y(k) = C x(k) + D u(k) + k + F v(k)
//
// All runs go at once: the states are rows (M, n), and every step is one product per matrix. The
// input has a value per time point (K = steps + 1) or per step; with K - 1 values the last output
// reads u = 0, which needs D to be absent. Disturbances have one value per step, noise one per time
// point. The result is a Trajectory of the given inputs, the states and the outputs, a test suite
// of one realization per run. Raises Error::dimension_mismatch if x0 is not (M, n), or an input has
// the wrong length; Error::not_supported if u, w or v is given and the system has no B, E or F.
//
// Syntax:
//           Trajectory T = sys.simulate(x0, t_final);
//           Trajectory T = sys.simulate(x0, t_final, u);
//           Trajectory T = sys.simulate(x0, t_final, u, w);
//           Trajectory T = sys.simulate(x0, t_final, u, w, v);
//
// Inputs:
//           sys - a linear discrete-time system
//           x0 - the initial states of M runs (M, n)
//           t_final - the time horizon, a multiple of the sampling time
//           u - the inputs (needs B): one vector (m), one row per time point (K, m) or (M, K, m);
//             optional, default: none
//           w - the disturbances (needs E): one vector (r), one row per step (steps, r) or (M,
//             steps, r); optional, default: none
//           v - the noise (needs F): one vector (s), one row per time point (K, s) or (M, K, s);
//             optional, default: none
//
// Outputs:
//           T - the runs at the times k dt, k = 0..K - 1, with u (M, K, m), the states x (M, 1, K,
//             n) and the outputs y (M, 1, K, p)
//
// See also: reach, general_output_model

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input has neither K time points nor one per step (without a feedthrough D).
void aux_check_length(int64_t length, int64_t K, int64_t steps, bool has_D) {
    if (!(length == K || (length == steps && !has_D))) {
        CORA_FAIL(Error::dimension_mismatch, "u needs " + std::to_string(K) + " time points (" +
                                                 std::to_string(steps) + " without D)");
    }
}

/// Raises if the initial states are no rows of the dimension, or a signal has no matrix to enter
/// by.
void aux_check_inputs(const LinearSysDT &self, const Tensor &x0, double t_final,
                      const std::optional<Tensor> &u, const std::optional<Tensor> &w,
                      const std::optional<Tensor> &v) {
    if (!(x0.defined() && x0.ndim() == 2 && x0.shape()[1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the initial states must be rows (M, " + std::to_string(self.dim()) + ")");
    }
    if (!(!u || self.input_dim() > 0)) {
        CORA_FAIL(Error::not_supported, std::string("the system has no inputs"));
    }
    if (!(!w || self.E().has_value())) {
        CORA_FAIL(Error::not_supported, std::string("w needs the disturbance matrix E"));
    }
    if (!(!v || self.F().has_value())) {
        CORA_FAIL(Error::not_supported, std::string("v needs the noise matrix F"));
    }
    // the length of the input, for the steps of the horizon
    if (u) {
        const int64_t steps = priv_steps(self, t_final), K = steps + 1;
        aux_check_length(u->ndim() == 1 ? K : u->shape()[u->ndim() - 2], K, steps,
                         self.D().has_value());
    }
}


// The steps ---------------------------------------------------------------------------------------

/// The signals of every time point: the input (one per step gets a zero for the last output), the
/// disturbance (per step) and the noise (per time point).
struct Signals {
    std::optional<Tensor> u, w, v;
};

/// A constant signal, one vector or a row per run, held over `length` time points.
std::optional<Tensor> aux_held(const std::optional<Tensor> &a, int64_t length) {
    if (!a || a->ndim() != 2) {
        return a;
    }
    return a->expand_dims(1).broadcast_to(Shape{a->shape()[0], length, a->shape()[1]});
}

/// The matrices of the system.
struct Matrices {
    const Tensor &A;
    const std::optional<Tensor> &B, &C, &D, &E, &F, &c, &k;
};

/// The signals of the given inputs of M realizations over the steps.
Signals aux_signals(const LinearSysDT &sys, int64_t M, int64_t steps,
                    const std::optional<Tensor> &u, const std::optional<Tensor> &w,
                    const std::optional<Tensor> &v) {
    const int64_t K = steps + 1;
    Signals s;
    if (u) {
        const int64_t length = u->ndim() == 1 ? K : u->shape()[u->ndim() - 2];
        s.u = priv_signal(*u, M, length, sys.input_dim(), "u");
        if (length == steps) {
            s.u = Tensor::concat({*s.u, s.u->zeros_like(Shape{M, 1, sys.input_dim()})}, 1);
        }
    }
    if (w) {
        s.w = priv_signal(*w, M, steps, sys.disturbance_dim(), "w");
    }
    if (v) {
        s.v = priv_signal(*v, M, K, sys.noise_dim(), "v");
    }
    return s;
}

/// The signal at time point i of the realizations: rows.
Tensor aux_at(const std::optional<Tensor> &s, int64_t i) {
    return s->slice(1, i, i + 1).squeeze(1);
}

/// The output at time point i of the states x, rows times the transposed matrices.
Tensor aux_output(const Matrices &m, const Signals &sig, const Tensor &x, int64_t i) {
    Tensor y = m.C ? x.matmul(m.C->matrix_transpose()) : x;
    if (m.D && sig.u) {
        y = y + aux_at(sig.u, i).matmul(m.D->matrix_transpose());
    }
    if (m.k) {
        y = y + *m.k;
    }
    if (sig.v) {
        y = y + aux_at(sig.v, i).matmul(m.F->matrix_transpose());
    }
    return y;
}

/// The trajectory of the states and outputs at the steps + 1 time points, stacked along axis 1,
/// then the realization axis comes in front of it.
Trajectory aux_run(const Matrices &m, const Tensor &x0, const Signals &sig, int64_t steps,
                   double time_step) {
    std::vector<Tensor> xs{x0}, ys{aux_output(m, sig, x0, 0)};
    Tensor x = x0;
    for (int64_t i = 0; i < steps; ++i) {
        x = x.matmul(m.A.matrix_transpose());
        if (m.B && sig.u) {
            x = x + aux_at(sig.u, i).matmul(m.B->matrix_transpose());
        }
        if (m.c) {
            x = x + *m.c;
        }
        if (sig.w) {
            x = x + aux_at(sig.w, i).matmul(m.E->matrix_transpose());
        }
        xs.push_back(x);
        ys.push_back(aux_output(m, sig, x, i + 1));
    }
    const Tensor X = Tensor::stack(xs, 1).expand_dims(1);
    const Tensor Y = Tensor::stack(ys, 1).expand_dims(1);
    return Trajectory(sig.u, X, Y, {}, time_step);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Trajectory LinearSysDT::simulate(const Tensor &x0, double t_final, const std::optional<Tensor> &u,
                                 const std::optional<Tensor> &w,
                                 const std::optional<Tensor> &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x0, t_final, u, w, v);
    }

    // 1. the steps, and the signals of every time point
    const int64_t steps = priv_steps(*this, t_final);
    // 2. the signals of the runs
    const Signals signals = aux_signals(*this, x0.shape()[0], steps, u, w, v);

    // 3. the states and outputs at every time point
    const Matrices matrices{A_, B_, C_, D_, E_, F_, c_, k_};
    // 4. the runs
    return aux_run(matrices, x0, signals, steps, time_step());
}


// The problem of every system ---------------------------------------------------------------------

Trajectory LinearSysDT::simulate_impl(const SimulationProblem &problem) const {
    // 1. the input of the problem, as the signal simulate reads
    const std::optional<Tensor> u = priv_simulation_input(problem, time_step());
    // 2. the constant disturbance at the steps and the constant noise at the time points
    const int64_t steps = priv_steps(*this, problem.t_final);
    const std::optional<Tensor> w = aux_held(problem.disturbance, steps),
                                v = aux_held(problem.noise, steps + 1);
    // 3. the runs
    return simulate(problem.initial_state, problem.t_final, u, w, v);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

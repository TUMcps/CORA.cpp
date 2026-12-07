// simulate - runs of x(k+1) = A x + B u + c + E w, y = C x + D u + k + F v, as CORA's simulate
//
// All runs at once: the states are rows (M, n), and every step is one product per matrix. The
// input has a value per time point (K = steps + 1) or per step; with K - 1 values the last
// output reads u = 0, which needs D to be absent, as in CORA. Disturbances have one value per
// step, noise one per time point. The result is a Trajectory of the given inputs, the states and
// the outputs, so it is a test suite of one realization per run.
//
// Syntax:
//           T = sys.simulate(x0, t_final);
//           T = sys.simulate(x0, t_final, u);
//           T = sys.simulate(x0, t_final, u, w);
//           T = sys.simulate(x0, t_final, u, w, v);
//
// Inputs:
//           x0 - the initial states (M, n), t_final - a multiple of the sampling time
//           u, w, v - the signals: a vector, one row per time point, or (M, ., .)
//           t_final - a number
//
// Outputs:
//           T - u (M, K, m), x (M, 1, K, n) and y (M, 1, K, p) at the times k*dt
//
// See also: reach, compute_go

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSysDT/simulate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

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
        CORA_FAIL(Error::dimension_mismatch, "simulate: u needs " + std::to_string(K) +
                                                 " time points (" + std::to_string(steps) +
                                                 " without D)");
    }
}

/// Raises if the initial states are no rows of the dimension, or a signal has no matrix to enter
/// by.
void aux_check_inputs(const LinearSysDT &self, const Tensor &x0, double t_final,
                      const std::optional<Tensor> &u, const std::optional<Tensor> &w,
                      const std::optional<Tensor> &v) {
    if (!(x0.defined() && x0.ndim() == 2 && x0.shape()[1] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "simulate: the initial states must be rows (M, " +
                                                 std::to_string(self.dim()) + ")");
    }
    if (!(!u || self.input_dim() > 0)) {
        CORA_FAIL(Error::not_supported, std::string("simulate: the system has no inputs"));
    }
    if (!(!w || self.E().has_value())) {
        CORA_FAIL(Error::not_supported, std::string("simulate: w needs the disturbance matrix E"));
    }
    if (!(!v || self.F().has_value())) {
        CORA_FAIL(Error::not_supported, std::string("simulate: v needs the noise matrix F"));
    }
    // the length of the input, for the steps of the horizon
    if (u) {
        const int64_t steps = priv_steps(self, t_final, "simulate"), K = steps + 1;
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
    const int64_t steps = priv_steps(*this, t_final, "simulate");
    // 2. the signals of the runs
    const Signals signals = aux_signals(*this, x0.shape()[0], steps, u, w, v);

    // 3. the states and outputs at every time point
    const Matrices matrices{A_, B_, C_, D_, E_, F_, c_, k_};
    // 4. the runs
    return aux_run(matrices, x0, signals, steps, time_step_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

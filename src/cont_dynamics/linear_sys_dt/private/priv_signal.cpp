// priv_signal - signals brought to one shape, and the number of steps of a horizon
//
// A signal of simulate (an input, a disturbance, a noise) may be one vector for every run and time
// point, one row per time point, or one row per run and time point; priv_signal broadcasts it to
// (M, length, dim) without copying. priv_steps checks that a horizon is a multiple of the sampling
// time, as CORA's simulate does.
//
// Syntax:
//           Tensor u = priv_signal(u, M, K, m, "u");
//           int64_t steps = priv_steps(sys, T, "op");
//
// Inputs:
//           a - the signal, M - the runs, length - the time points, dim - its components
//
// Outputs:
//           the signal (M, length, dim); the number of steps
//
// See also: simulate, general_output_model

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the shapes of signals, which CORA's simulate checks in aux_uwv.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Tensor priv_signal(const Tensor &a, int64_t M, int64_t length, int64_t dim, const char *what) {
    const auto wrong = [&] {
        return std::string(what) + " must be a vector (" + std::to_string(dim) +
               "), one row per time point (" + std::to_string(length) + ", " + std::to_string(dim) +
               ") or per run (" + std::to_string(M) + ", " + std::to_string(length) + ", " +
               std::to_string(dim) + ")";
    };
    // the shape decides which of the three forms it is
    const bool ok =
        a.shape().back() == dim &&
        (a.ndim() == 1 || (a.ndim() == 2 && a.shape()[0] == length) ||
         (a.ndim() == 3 && a.shape()[1] == length && (a.shape()[0] == M || a.shape()[0] == 1)));
    if (!ok) {
        CORA_FAIL(Error::dimension_mismatch, wrong());
    }
    if (a.ndim() == 1) {
        return a.reshape(Shape{1, 1, dim}).broadcast_to(Shape{M, length, dim});
    }
    if (a.ndim() == 2) {
        return a.reshape(Shape{1, length, dim}).broadcast_to(Shape{M, length, dim});
    }
    return a.broadcast_to(Shape{M, length, dim});
}

int64_t priv_steps(const LinearSysDT &sys, double t_final, const char *op) {
    return priv_steps(sys.time_step(), t_final, op);
}

int64_t priv_steps(double dt, double t_final, const char *op) {
    if (!(t_final >= 0) || !std::isfinite(t_final)) {
        CORA_FAIL(Error::wrong_value, std::string(op) + ": t_final must be finite and >= 0");
    }
    const auto steps = int64_t(std::floor(t_final / dt + numerics::kStepCount));
    // the final time is a multiple of the sampling time
    if (std::abs(double(steps) * dt - t_final) > numerics::kStepCount * dt) {
        CORA_FAIL(Error::wrong_value,
                  std::string(op) + ": the final time has to be a multiple of the sampling time");
    }
    return steps;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

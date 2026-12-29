// priv_signals - signals brought to one shape, and the number of steps of a horizon
//
// A signal of simulate (an input, a disturbance, a noise) may be one vector for every run and time
// point, one row per time point, or one row per run and time point; priv_signal broadcasts it to
// (M, length, dim) without copying. priv_steps checks that a horizon is a multiple of the
// sampling time.
//
// Syntax:
//           Tensor u = priv_signal(a, M, length, dim, what);
//           int64_t steps = priv_steps(sys, t_final);
//           int64_t steps = priv_steps(dt, t_final);
//
// Inputs:
//           a - the signal (dim), (length, dim) or (M, length, dim)
//           M - the number of runs
//           length - the number of time points
//           dim - the number of components of the signal
//           what - the name of the signal in the error message: any string
//           sys - the discrete-time system
//           dt - the sampling time
//           t_final - the horizon, a multiple of the sampling time
//
// Outputs:
//           u - the signal (M, length, dim)
//           steps - the number of steps of the horizon
//
// See also: simulate, general_output_model

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the shapes of signals, which CORA's simulate checks in aux_uwv.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for more steps of the sampling time than a run can count.
void aux_check_count(double count) {
    if (!(count < double(std::numeric_limits<int32_t>::max()))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("t_final asks for more than 2^31 steps of the sampling time"));
    }
}

/// Whether the shape of a is one of the three forms of a signal.
bool aux_has_signal_shape(const Tensor &a, int64_t M, int64_t length, int64_t dim) {
    return a.shape().back() == dim &&
           (a.ndim() == 1 || (a.ndim() == 2 && a.shape()[0] == length) ||
            (a.ndim() == 3 && a.shape()[1] == length && (a.shape()[0] == M || a.shape()[0] == 1)));
}

/// The message of a signal that has none of the forms.
std::string aux_wrong_shape(const char *what, int64_t M, int64_t length, int64_t dim) {
    return std::string(what) + " must be a vector (" + std::to_string(dim) +
           "), one row per time point (" + std::to_string(length) + ", " + std::to_string(dim) +
           ") or per run (" + std::to_string(M) + ", " + std::to_string(length) + ", " +
           std::to_string(dim) + ")";
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor priv_signal(const Tensor &a, int64_t M, int64_t length, int64_t dim, const char *what) {
    // 1. the shape decides which of the three forms it is; any other is refused
    if (!aux_has_signal_shape(a, M, length, dim)) {
        CORA_FAIL(Error::dimension_mismatch, aux_wrong_shape(what, M, length, dim));
    }
    // 2. one vector holds for every run and time point
    if (a.ndim() == 1) {
        return a.reshape(Shape{1, 1, dim}).broadcast_to(Shape{M, length, dim});
    }
    // 3. one row per time point holds for every run
    if (a.ndim() == 2) {
        return a.reshape(Shape{1, length, dim}).broadcast_to(Shape{M, length, dim});
    }
    // 4. one row per run and time point is the signal
    return a.broadcast_to(Shape{M, length, dim});
}

int64_t priv_steps(const LinearSysDT &sys, double t_final) {
    // 1. the steps of the horizon at the sampling time of the system
    return priv_steps(sys.time_step(), t_final);
}

int64_t priv_steps(double dt, double t_final) {
    // 1. the horizon is finite and not negative
    if (!(t_final >= 0) || !std::isfinite(t_final)) {
        CORA_FAIL(Error::wrong_value, std::string("t_final must be finite and >= 0"));
    }
    // 2. the number of steps of the sampling time, which a run can count
    const double count = std::floor(t_final / dt + numerics::kStepCount);
    aux_check_count(count);
    const auto steps = int64_t(count);
    // 3. the final time is a multiple of the sampling time
    if (std::abs(double(steps) * dt - t_final) > numerics::kStepCount * dt) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the final time has to be a multiple of the sampling time"));
    }
    // 4. the number of steps
    return steps;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// priv_simulation_input - the input of a SimulationProblem as a discrete-time signal
//
// The simulate of a linear system and of an ARX model takes the input as one vector (m), one row
// per time point (K, m), or one row per run and time point (M, K, m). A SimulationProblem holds a
// constant input, (m) or one row per start point (N, m), or the input of each step in input_signal,
// each (m) or (N, m); this brings both to the form simulate reads.
//
// Syntax:
//           std::optional<Tensor> u = priv_simulation_input(problem, time_step);
//
// Inputs:
//           problem - the simulation problem with its input or input_signal
//           time_step - the sampling time, for the time points of a constant input
//
// Outputs:
//           u - the input (m), (K, m) or (M, K, m), K the number of time points; none without one
//
// See also: simulate, priv_signal

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: SimulationProblem is the problem of every system, which CORA has no counterpart of

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The input of each step, stacked over the steps: (K, m) for steps of one vector, (N, K, m) for
/// steps of one row per run.
Tensor aux_stacked(const std::vector<Tensor> &signal) {
    return Tensor::stack(signal, signal.front().ndim() == 1 ? 0 : 1);
}

/// The constant input as the signal: one vector as it is, one row per run held over the K time
/// points of the horizon; none without one.
std::optional<Tensor> aux_constant(const std::optional<Tensor> &input, double t_final,
                                   double time_step) {
    if (!input || input->ndim() == 1) {
        return input;
    }
    const int64_t K = priv_steps(time_step, t_final, "simulate") + 1;
    return input->expand_dims(1).broadcast_to(Shape{input->shape()[0], K, input->shape()[1]});
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<Tensor> priv_simulation_input(const SimulationProblem &problem, double time_step) {
    // 1. the input of each step, stacked over the steps
    if (problem.input_signal) {
        return aux_stacked(*problem.input_signal);
    }
    // 2. the constant input, one vector or one row per run
    return aux_constant(problem.input, problem.t_final, time_step);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //

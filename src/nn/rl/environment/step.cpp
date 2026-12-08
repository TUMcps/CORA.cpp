// step - one control step of the environments
//
// The action is held over dt: the plant is integrated by NonlinearSys::simulate (Runge-Kutta 4 on
// all environments at once, on the device) and sampled every time_step; the reward and the
// collision check read the sampled trajectory (N, T, n). An episode ends at the last step or on a
// collision (terminated), or is truncated at the time limit if the options say so. Raises
// Error::wrong_value before the first reset and Error::dimension_mismatch if the action is not (N,
// m).
//
// Syntax:
//           r = env.step(action);
//
// Inputs:
//           action - the actions of the N environments (N, m)
//
// Outputs:
//           r - the result: the observation (N, n), the reward (N), and the flags terminated and
//             truncated (N)
//
// See also: step_set, reset, cora/nn/rl/environment.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/step.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/runge_kutta4.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
#include "nn/rl/environment/private/priv_backend.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora::dynamics;

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The states (N, n) of a trajectory at each time as (N, T, n).
torch::Tensor aux_stack(const std::vector<Tensor> &trajectory) {
    std::vector<torch::Tensor> rows;
    rows.reserve(trajectory.size());
    for (const Tensor &x : trajectory) {
        rows.push_back(to_torch(x));
    }
    return torch::stack(rows, 1);
}

/// The states of the plant from the state under the action, held over dt and sampled every
/// time_step: (N, samples + 1, n).
torch::Tensor aux_simulate(const NonlinearSys &plant, const torch::Tensor &state,
                           const torch::Tensor &action, const EnvOptions &options,
                           int64_t samples) {
    SimulationProblem problem;
    problem.initial_state = from_torch(state);
    problem.input = from_torch(action);
    problem.t_final = options.dt;
    alg::RungeKutta4 rk;
    rk.time_step = options.dt / double(samples);
    rk.max_step = options.max_step;
    return aux_stack(plant.simulate(problem, rk).points());
}

/// The result with the flags: terminated on a collision or, if the time limit is terminal, at
/// the last step; truncated at the last step otherwise. The flags are on the environment's device.
StepResult aux_flags(const CollisionFn &collision, const EnvOptions &options,
                     const torch::Tensor &x, int64_t step_number,
                     const torch::TensorOptions &tensor_options) {
    StepResult out;
    const torch::TensorOptions flags =
        torch::TensorOptions().dtype(torch::kBool).device(tensor_options.device());
    const torch::Tensor collided =
        options.collision_check ? collision(x).to(flags) : torch::zeros({options.num_envs}, flags);
    const bool last = step_number == options.max_steps;
    const torch::Tensor limit = torch::full({options.num_envs}, last, flags);
    out.terminated = options.time_limit_terminal ? (collided | limit) : collided;
    out.truncated = options.time_limit_terminal ? torch::zeros_like(limit) : (limit & ~collided);
    return out;
}

/// The times of the samples of the step: from the start of the step, every time_step.
torch::Tensor aux_times(const EnvOptions &options, int64_t step_number, int64_t samples,
                        const torch::TensorOptions &tensor_options) {
    const double t0 = double(step_number - 1) * options.dt;
    return t0 + options.dt / double(samples) * torch::arange(samples + 1, tensor_options);
}

/// Raises if the environment was not reset or the action is not (num_envs, inputs).
void aux_check_step(const torch::Tensor &state, const torch::Tensor &action,
                    const EnvOptions &options, int64_t inputs) {
    if (!(state.defined())) {
        CORA_FAIL(Error::wrong_value, std::string("CtrlEnvironment::step: call reset first"));
    }
    if (!(action.dim() == 2 && action.size(0) == options.num_envs && action.size(1) == inputs)) {
        CORA_FAIL(Error::dimension_mismatch, "CtrlEnvironment::step: the action is (" +
                                                 std::to_string(options.num_envs) + ", " +
                                                 std::to_string(inputs) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

StepResult CtrlEnvironment::step(const torch::Tensor &action) {
    // check inputs
    InputChecks checks;

    // 1. fail before a reset or for an action of the wrong size
    aux_check_step(state_, action, options_, plant_.input_dim());
    // 2. the backend of the environment's device
    const BackendScope scope(priv_backend(tensor_options_.device()));
    // 3. the samples of the step: the action is held over dt, sampled every time_step
    const int64_t samples = int64_t(std::llround(options_.dt / options_.time_step));
    // 4. the states of the plant under the action
    const torch::Tensor x =
        aux_simulate(plant_, state_, action.to(tensor_options_), options_, samples);
    // 5. the flags: done at the last step or on a collision
    StepResult out = aux_flags(collision_, options_, x, step_number_, tensor_options_);
    // 6. the reward over the states and times
    out.reward = reward_(x, aux_times(options_, step_number_, samples, tensor_options_));
    // 7. the state after the step
    state_ = x.select(1, samples).clone();
    // 8. its observation
    out.observation = state_.clone();
    // 9. the next step
    ++step_number_;
    // 10. the result of the step
    return out;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

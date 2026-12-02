// step - one control step of the environments
//
// The action is held over dt: the plant is integrated by NonlinearSys::simulate (Runge-Kutta 4
// on all environments at once, on the device) and sampled every time_step; the reward and the
// collision check read the sampled trajectory. An episode ends at the last step or on a
// collision (terminal), or is truncated at the time limit if the options say so.
//
// Syntax:
//           StepResult r = env.step(action);
//
// Inputs:
//           action - the actions (N, m)
//
// Outputs:
//           r - the observation (N, n), reward (N), terminated and truncated (N)
//
// See also: step_set, reset, cora/nn/rl/environment.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/step.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/environment.h"
#include "nn/rl/environment/private/priv_backend.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The states (N, n) of a trajectory at each time as (N, T, n).
torch::Tensor aux_stack(const std::vector<Tensor> &trajectory) {
    std::vector<torch::Tensor> rows;
    for (const Tensor &x : trajectory) rows.push_back(to_torch(x));
    return torch::stack(rows, 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

StepResult CtrlEnvironment::step(const torch::Tensor &action) {
    // check inputs
    InputChecks checks;

    if (!(state_.defined()))
        CORA_FAIL(Error::wrong_value, std::string("CtrlEnvironment::step: call reset first"));
    if (!(action.dim() == 2 && action.size(0) == options_.num_envs &&
          action.size(1) == plant_.input_dim()))
        CORA_FAIL(Error::dimension_mismatch, "CtrlEnvironment::step: the action is (" +
                                                 std::to_string(options_.num_envs) + ", " +
                                                 std::to_string(plant_.input_dim()) + ")");
    const BackendScope scope(priv_backend(tensor_options_.device()));
    // the action is held over dt: the plant is integrated, sampled every time_step
    const int64_t samples = int64_t(std::llround(options_.dt / options_.time_step));
    SimulationProblem problem;
    problem.initial_state = from_torch(state_);
    problem.input = from_torch(action.to(tensor_options_));
    problem.t_final = options_.dt;
    alg::RungeKutta4 rk;
    rk.time_step = options_.dt / double(samples);
    rk.max_step = options_.max_step;
    const torch::Tensor x = aux_stack(plant_.simulate(problem, rk).points());
    const double t0 = double(step_number_ - 1) * options_.dt;
    const torch::Tensor t =
        t0 + options_.dt / double(samples) * torch::arange(samples + 1, tensor_options_);
    StepResult out;
    out.reward = reward_(x, t);
    state_ = x.select(1, samples).clone();
    out.observation = state_.clone();
    // CORA: done at the last step or on a collision; the flags on the environment's device
    const torch::TensorOptions flags =
        torch::TensorOptions().dtype(torch::kBool).device(tensor_options_.device());
    const torch::Tensor collided = options_.collision_check
                                       ? collision_(x).to(flags)
                                       : torch::zeros({options_.num_envs}, flags);
    const bool last = step_number_ == options_.max_steps;
    const torch::Tensor limit = torch::full({options_.num_envs}, last, flags);
    out.terminated = options_.time_limit_terminal ? (collided | limit) : collided;
    out.truncated = options_.time_limit_terminal ? torch::zeros_like(limit) : (limit & ~collided);
    ++step_number_;
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

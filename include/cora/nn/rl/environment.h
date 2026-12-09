// environment - what an agent acts in: batched environments on a device, and the control task
//
// An Environment resets to observations (N, n) and steps with actions (N, m), as the N environments
// run side by side on one device: it returns the next observations, the rewards, and per
// environment whether the episode terminated (a collision, the end of the task: no future reward)
// or was truncated (the time limit). Any simulator implements it: a Gymnasium environment (Python),
// or a learned dynamics model. CtrlEnvironment is the control task: the plant is a
// NonlinearSys, the action is held over the control step dt, the plant is integrated by
// Runge-Kutta on the device, and a reward and a collision check are functions of the sampled
// trajectory (N, T, n). Set-valued steps are step_set: the reachable set of
// the closed loop for the action set of an agent over the control step, a different method rather
// than a mode of the same one.
//
// Syntax:
//           CtrlEnvironment env(plant, reward, collision, options);
//           obs = env.reset();
//           StepResult r = env.step(action);
//           SetStep s = env.step_set(state, action, step_number);
//
// Inputs:
//           plant - the nonlinear system x' = f(x, u)
//           reward - a function of the trajectories (N, T, n) and the times (T) to the rewards (N)
//           collision - a function of the trajectories (N, T, n) and the times (T) to flags (N)
//           options - EnvOptions
//           state - the zonotope of the states
//           action - the actions of the N environments (N, m) for step, the zonotope of the action
//             for step_set
//           step_number - the number of the control step, 1 for the first
//
// Outputs:
//           obs - the observations after a reset (N, n)
//           r - r.observation (N, n), r.reward (N), r.terminated and r.truncated (N)
//           s - the next state set, the reward, the end of the episode and the reachable set
//
// See also: cora/nn/rl/agent.h, cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h, docs/nn_rl.md
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@ctrlEnvironment/ctrlEnvironment.m
// CORA: nn/rl/@ctrlEnvironment/reset.m
// CORA: nn/rl/@ctrlEnvironment/step.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/linearization.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <cstdint>
#include <string>
#include <torch/torch.h>

#include <functional>
#include <vector>

namespace cora::nn::rl {
// The environments --------------------------------------------------------------------------------

/// What one step of N environments returns: the observations (N, n), the rewards (N), and the
/// flags (N, bool) of an episode that ended in a terminal state, or by the time limit.
struct StepResult {
    /// The observation after a step.
    torch::Tensor observation;
    /// The reward of the step.
    torch::Tensor reward;
    /// Whether the episode ended in a terminal state.
    torch::Tensor terminated;
    /// Whether the episode was cut off.
    torch::Tensor truncated;
};

/// What an agent acts in: batched environments on a device.
class Environment {
  public:
    /// Deletes an environment through a pointer to the base.
    virtual ~Environment() = default;
    /// The number of environments that run side by side.
    virtual int64_t num_envs() const { return 1; }

    /// The number of observations.
    virtual int64_t observation_dim() const = 0;

    /// The number of actions.
    virtual int64_t action_dim() const = 0;
    /// Starts new episodes: the observations (N, n).
    virtual torch::Tensor reset() = 0;
    /// One step with the actions (N, m); the rows of finished episodes are ignored by the caller.
    virtual StepResult step(const torch::Tensor &action) = 0;
};


// The functions of a task -------------------------------------------------------------------------

/// The reward (N) of the sampled trajectories (N, T, n) at the times (T) of a control step.
using RewardFn = std::function<torch::Tensor(const torch::Tensor &x, const torch::Tensor &t)>;
/// Whether the trajectories (N, T, n) collide (N, bool).
using CollisionFn = std::function<torch::Tensor(const torch::Tensor &x)>;
/// The reward of the reachable set of a control step (the states and the action: n + m
/// dimensions), and whether the set of the states (n dimensions) collides. The sets are on the
/// environment's device: a direction or a bound made in the function belongs there too.
using SetRewardFn = std::function<double(const dynamics::ReachSet<> &R)>;

/// A function that tells whether a reachable set collides.
using SetCollisionFn = std::function<bool(const dynamics::ReachSet<> &R)>;

/// The options of the environment: the initial states, the time scales, the task's length, and the
/// algorithm of the set-valued steps.
struct EnvOptions {
    /// The interval of the initial states and how a state is drawn from it ('symmetric': a corner).
    std::vector<double> x0_inf, x0_sup;

    /// Where the initial state of an episode is drawn.
    enum class Initial {
        /// Uniformly from the initial set.
        uniform,
        /// Symmetrically around the center of the initial set.
        symmetric,
        /// At the center of the initial set.
        center,
        /// At the lower end of the initial set.
        inf,
        /// At the upper end of the initial set.
        sup,
    };
    /// Where the initial state is drawn.
    Initial initial = Initial::uniform;
    double dt = 0.1;         ///< the control step: the action is held this long
    double time_step = 0.01; ///< the sampling of the trajectory, and the step of set-valued steps
    double max_step = 0.01;  ///< the largest integration step of the Runge-Kutta method
    int64_t max_steps = 30;  ///< control steps per episode
    /// Whether a reachable set is checked for collisions.
    bool collision_check = true;
    /// The episode ends at max_steps as terminal (no bootstrap); false: truncated.
    bool time_limit_terminal = true;
    /// The number of environments that run in parallel.
    int64_t num_envs = 1;
    /// The seed of the random choices.
    uint64_t seed = 1;
    /// The device of the environments.
    std::string device = "cpu";
    /// The algorithm of the set-valued steps: lin, tensor order 3, 4 Taylor terms, zonotope order
    /// 200.
    dynamics::alg::Linearization reach = defaults();

    /// The default options of the reachability algorithm of the plant.
    static dynamics::alg::Linearization defaults();

    /// Refuses invalid options for a state dimension n.
    void validate(int64_t n) const;
};

/// The result of a set-valued step: the zonotope of the next states, the reward, the end of the
/// episode, and the reachable set of the step (the states and the action). `failed`: the
/// reachability analysis of the step failed (the reward is -1e8, the episode ends).
struct SetStep {
    /// The state set after the step.
    sets::Zonotope state;
    /// The reward of the step.
    double reward = 0.0;
    /// Whether the episode is done.
    bool done = false;
    /// The reachable set of the step.
    dynamics::ReachSet<> reach;
    /// Whether the reachability analysis of the step failed.
    bool failed = false;
};


// The control environment ----------------------------------------------------------------------

/// The control task of CORA: a plant with a reachability step, a reward and a collision check.
class CtrlEnvironment : public Environment {
  public:
    /// The plant x' = f(x, u) (u: the action, of the size of the actions); the reward and the
    /// collision check are of the sampled trajectories of a step.
    CtrlEnvironment(const dynamics::NonlinearSys &plant, RewardFn reward, CollisionFn collision,
                    const EnvOptions &options = {});
    /// The functions of the set-valued steps: the reward and the collision on a reachable set.
    void set_set_functions(SetRewardFn reward, SetCollisionFn collision);

    /// The number of environments.
    int64_t num_envs() const override { return options_.num_envs; }

    /// The number of observations: the states of the plant.
    int64_t observation_dim() const override { return plant_.dim(); }

    /// The number of actions: the inputs of the plant.
    int64_t action_dim() const override { return plant_.input_dim(); }

    /// Resets the environments and returns their observations.
    torch::Tensor reset() override;

    /// Applies an action to every environment and returns the result.
    StepResult step(const torch::Tensor &action) override;
    /// The step number of the next step, 1 after a reset.
    int64_t step_number() const { return step_number_; }
    /// How the next episodes start.
    void set_initial(EnvOptions::Initial initial) { options_.initial = initial; }
    /// The states now (N, n).
    const torch::Tensor &state() const { return state_; }

    /// The options of the environment.
    const EnvOptions &options() const { return options_; }

    /// The plant of the environment.
    const dynamics::NonlinearSys &plant() const { return plant_; }

    /// The set of the initial states: the interval enclosure of x0 as a zonotope, or its
    /// center/inf/sup point.
    sets::Zonotope initial_set(EnvOptions::Initial initial) const;
    /// The reachable set of the control step number `step_number` from the zonotope `state` of
    /// the states with the zonotope `action` (over the same generators, then zero-padded as
    /// zero-padded); a step that cannot be computed has the reward -1e8 and is done.
    SetStep step_set(const sets::Zonotope &state, const sets::Zonotope &action,
                     int64_t step_number) const;

  private:
    dynamics::NonlinearSys plant_, closed_loop_;
    RewardFn reward_;
    CollisionFn collision_;
    SetRewardFn set_reward_;
    SetCollisionFn set_collision_;
    EnvOptions options_;
    torch::Tensor state_;
    torch::Generator generator_;
    int64_t step_number_ = 1;
    torch::TensorOptions tensor_options_;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

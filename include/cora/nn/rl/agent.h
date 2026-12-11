// agent - DDPG and TD3 agents with point-based and set-based training
//
// An Agent is an actor, one or two critics, their targets and a replay buffer on one device, with
// the steps of a training: act() the actor's action, explore() its action with exploration noise
// (or an attacked observation), observe() a transition into the buffer, update() one step of the
// critics, the actor and the targets on a batch, and train() the loop over episodes of an
// Environment (DdpgAgent and Td3Agent are the two subclasses: TD3 takes the smaller of two critics
// as the target and smooths it by noise). Everything is a
// method on its own, so that a program can write its own loop; every random number comes from the
// agent's seeded CPU generators (the seed in the options), never torch's global one, so a seed
// gives the same run on every device up to the device's floating point. Set-based training is
// chosen by the options of the actor and the critic (options.h).
//
// Syntax:
//           DdpgAgent agent(actor_nn, critic_nn, options);
//           RlHistory h = agent.train(env, {});
//           Td3Agent agent(actor_nn, critic_nn1, critic_nn2, options);
//           a = agent.act(obs);
//           agent.observe(t);
//           if (agent.ready()) agent.update();
//
// Inputs:
//           actor_nn - the actor's dense chain (n -> m)
//           critic_nn - the critic's dense chain (n + m -> 1)
//           critic_nn1 - the first critic of TD3 (n + m -> 1)
//           critic_nn2 - the second critic of TD3 (n + m -> 1)
//           options - DdpgOptions or Td3Options
//           env - the environment of the episodes, which resets and steps the plant
//           obs - the observations (B, n)
//           t - a transition
//
// Outputs:
//           h - h.reward, the return of every episode; h.q0, the first value; the losses per
//             episode
//           a - the actions (B, m)
//
// See also: cora/nn/rl/options.h, cora/nn/rl/environment.h, cora/nn/rl/losses.h, docs/nn_rl.md
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.
//    [2] T. Lillicrap et al. "Continuous control with deep reinforcement learning", ICLR 2016.
//    [3] S. Fujimoto, H. van Hoof, D. Meger. "Addressing function approximation error in
//        actor-critic methods", ICML 2018.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/agentRL.m
// CORA: nn/rl/agents/@agentRL/train.m
// CORA: nn/rl/agents/agentDDPG.m
// CORA: nn/rl/agents/agentTD3.m
// CORA: nn/rl/agents/agentDDPG.m:saveobj
// CORA: nn/rl/agents/agentTD3.m:saveobj

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/rl_train_options.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/rl/replay_buffer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

namespace cora::nn::rl {
// The records -------------------------------------------------------------------------------------

/// The history of a training: per episode the mean losses of its updates (center and size of the
/// actor and the critic), the return, and the value of the first action; the time of the training.
struct RlHistory {
    /// The centers of the actor loss over the episodes.
    std::vector<double> actor_center;
    /// The volumes of the actor loss over the episodes.
    std::vector<double> actor_vol;
    /// The centers of the critic loss over the episodes.
    std::vector<double> critic_center;
    /// The volumes of the critic loss over the episodes.
    std::vector<double> critic_vol;
    /// The reward over the episodes.
    std::vector<double> reward;
    /// The initial value q0 over the episodes.
    std::vector<double> q0;
    double train_time = 0.0; ///< seconds
    /// Whether the training stopped early.
    bool stopped_early = false;
};

/// The losses of one update as scalars on the device (no transfer to the host); the actor's are 0
/// where it was not updated (TD3's policy delay).
struct UpdateResult {
    /// The center of the critic loss.
    torch::Tensor critic_center;
    /// The volume of the critic loss.
    torch::Tensor critic_vol;
    /// The center of the actor loss.
    torch::Tensor actor_center;
    /// The volume of the actor loss.
    torch::Tensor actor_vol;
    /// Whether the actor was updated in this step.
    bool actor_updated = false;
};


// The agent ---------------------------------------------------------------------------------------

/// The agent: an actor, its critics and a replay buffer, trained by DDPG or TD3.
class Agent {
  public:
    /// Deletes an agent through a pointer to the base.
    virtual ~Agent();

    /// An agent cannot be copied.
    Agent(const Agent &) = delete;

    /// An agent cannot be assigned.
    Agent &operator=(const Agent &) = delete;

    /// The options of the agent.
    const AgentOptions &options() const { return options_; }

    /// The actor of the agent.
    Actor &actor() { return *actor_; }

    /// The actor of the agent, read only.
    const Actor &actor() const { return *actor_; }

    /// The critic with an index.
    Critic &critic(std::size_t i = 0) { return *critics_.at(i); }

    /// The critic with an index, read only.
    const Critic &critic(std::size_t i = 0) const { return *critics_.at(i); }

    /// The number of critics.
    std::size_t num_critics() const { return critics_.size(); }

    /// The replay buffer of the agent.
    ReplayBuffer &buffer() { return *buffer_; }
    /// The dtype and device of the networks and the buffer.
    const torch::TensorOptions &tensor_options() const { return tensor_options_; }
    /// The actor's network, trained, detached, as a NeuralNetwork (dtype and device as they are).
    NeuralNetwork actor_network() const { return actor_->module()->trained(); }

    /// The actions (N, m) of the actor at the observations (N, n): no noise, no graph.
    torch::Tensor act(const torch::Tensor &observation) const;
    /// The action sets of the actor over the noise ball of the observations: center (N, m) and
    /// generators (N, q, m), q the generators of the buffer (the actor's, with its errors).
    SetValue act_set(const torch::Tensor &observation) const;
    /// The action that is executed while training: the actor's action at the observation (attacked,
    /// for an adversarial actor), plus `factor` times the noise `e` (N, m), clamped to [-1, 1] if
    /// the actor's last layer has an activation.
    torch::Tensor explore(const torch::Tensor &observation, const torch::Tensor &noise,
                          double factor);
    /// Stores a transition: for a set-based critic its action's generators are those of the
    /// actor's set at the state, whatever the executed action.
    void observe(const torch::Tensor &state, const torch::Tensor &action,
                 const torch::Tensor &reward, const torch::Tensor &next_state,
                 const torch::Tensor &terminated);
    /// Whether the buffer has a batch (the training starts once it has batch_size transitions).
    bool ready() const;
    /// One step on a batch from the buffer: the critics, then the actor, then the targets.
    UpdateResult update();
    /// The loop of the training: `episodes` episodes of the environment, an update after every
    /// step once the buffer has a batch.
    RlHistory train(Environment &env, const RlTrainOptions &options = {},
                    std::ostream *log = nullptr);
    /// The temporal-difference targets (B, 1) of a batch with the target networks.
    virtual torch::Tensor target_values(const Batch &batch) = 0;
    /// The noise of the exploration, advanced one step per call.
    torch::Tensor next_exploration(const torch::Tensor &previous);
    /// The seeded generator of the agent (exploration, attacks, target smoothing).
    torch::Generator &generator() { return generator_; }

    /// Saves the agent to one file (torch's archive format): the networks, their targets and
    /// optimizers, the options, the generators and the count of updates; the replay buffer's
    /// rows only with `with_buffer` (train() starts from an empty buffer anyway).
    void save(const std::string &path, bool with_buffer = false) const;
    /// The agent of a file of save, a DdpgAgent or a Td3Agent, on `device` (empty: the saved one):
    /// it acts as the saved one did and trains on from where it stopped.
    static std::unique_ptr<Agent> load(const std::string &path, const std::string &device = "");

  protected:
    Agent(const AgentOptions &options, const NeuralNetwork &actor,
          const std::vector<NeuralNetwork> &critics);
    /// Whether an update step also updates the actor and the targets (TD3's policy delay).
    virtual bool update_actor() const { return true; }

    AgentOptions options_;
    torch::TensorOptions tensor_options_;
    std::unique_ptr<Actor> actor_;
    std::vector<std::unique_ptr<Critic>> critics_;
    std::unique_ptr<ReplayBuffer> buffer_;
    torch::Generator generator_;
    int64_t updates_ = 0;
};


// DDPG and TD3 ------------------------------------------------------------------------------------

/// The DDPG agent: one critic and noise added to the action.
class DdpgAgent : public Agent {
  public:
    /// The DDPG agent of an actor and a critic network.
    DdpgAgent(const NeuralNetwork &actor, const NeuralNetwork &critic,
              const DdpgOptions &options = {});

    /// The target values of a batch, with one critic.
    torch::Tensor target_values(const Batch &batch) override;
};

/// The TD3 agent: two critics, delayed updates and noise on the target.
class Td3Agent : public Agent {
  public:
    /// The TD3 agent of an actor and two critic networks.
    Td3Agent(const NeuralNetwork &actor, const NeuralNetwork &critic1, const NeuralNetwork &critic2,
             const Td3Options &options = {});

    /// The target values of a batch, as the smaller of the two critics.
    torch::Tensor target_values(const Batch &batch) override;

    /// The options of TD3.
    const Td3Options &td3_options() const { return td3_; }

  protected:
    bool update_actor() const override;

  private:
    Td3Options td3_;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

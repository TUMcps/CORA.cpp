// agent - the constructors of Agent, DdpgAgent and Td3Agent
//
// An agent is an actor, one (DDPG) or two (TD3) critics with their targets, and a replay buffer
// on one device: the options' device, the actor network's dtype. A set-based critic stores the
// generators of the action sets, so the buffer gets their rows. Raises Error::dimension_mismatch if
// a critic does not map the state and the action (n + m inputs) to one value, and the errors of
// the options' validate.
//
// Syntax:
//           DdpgAgent agent(actor_nn, critic_nn, options);
//           Td3Agent agent(actor_nn, critic_nn1, critic_nn2, options);
//
// Inputs:
//           actor_nn - the actor's dense chain (n -> m)
//           critic_nn - the critic's dense chain (n + m -> 1)
//           critic_nn1 - the first critic of TD3 (n + m -> 1)
//           critic_nn2 - the second critic of TD3 (n + m -> 1)
//           options - DdpgOptions or Td3Options
//
// Outputs:
//           agent - the agent
//
// See also: cora/nn/rl/agent.h
//
// References:
//    [1] T. Lillicrap et al. "Continuous control with deep reinforcement learning", ICLR 2016.
//    [2] S. Fujimoto, H. van Hoof, D. Meger. "Addressing function approximation error in
//        actor-critic methods", ICML 2018.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/agentRL.m
// CORA: nn/rl/agents/agentDDPG.m
// CORA: nn/rl/agents/agentTD3.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/rl/replay_buffer.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cstdint>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The dtype and device of the agent: the options' device, the network's dtype.
torch::TensorOptions aux_tensor_options(const AgentOptions &options, const NeuralNetwork &actor) {
    // the network's own unless the options say, from the bias: a convolution has no matrix
    const Tensor &b = actor.pairs().layers.front().b;
    // NOLINTNEXTLINE(backend): the agent lives on libtorch, a network of another backend is moved
    const bool on_torch = is_torch(b);
    const torch::Tensor w = on_torch ? to_torch(b) : torch::Tensor();
    const torch::Device home = on_torch ? w.device() : torch::Device(torch::kCPU);
    const torch::Device device = options.device.empty() ? home : torch_device(options.device);
    return torch::TensorOptions()
        .dtype(on_torch ? w.scalar_type() : torch::kFloat64)
        .device(device);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Agent::Agent(const AgentOptions &options, const NeuralNetwork &actor,
             const std::vector<NeuralNetwork> &critics)
    : options_(options), tensor_options_(aux_tensor_options(options, actor)),
      generator_(torch::make_generator<torch::CPUGeneratorImpl>(options.seed)) {
    // 1. validate the options
    options_.validate();
    // 2. the dimensions of the networks
    const int64_t n = actor.input_dim(), m = actor.output_dim();
    // 3. the critics fit the actor
    for (const NeuralNetwork &c : critics) {
        if (!(c.input_dim() == n + m && c.output_dim() == 1)) {
            CORA_FAIL(Error::dimension_mismatch, "a critic maps the state and the action (" +
                                                     std::to_string(n + m) +
                                                     " inputs) to a value (1 output)");
        }
    }
    // 4. the actor
    actor_ = std::make_unique<Actor>(actor, options_.actor, tensor_options_);
    // 5. the critics
    for (const NeuralNetwork &c : critics) {
        critics_.push_back(std::make_unique<Critic>(c, options_.critic, tensor_options_));
    }
    // 6. a set-based critic stores the generators of the action sets
    const bool set_critic = std::holds_alternative<SetCritic>(options_.critic.method);
    // 7. the generators of the action set
    const int64_t gens = set_critic ? actor_->action_generators(options_.noise) : 0;
    // 8. the replay buffer
    buffer_ = std::make_unique<ReplayBuffer>(options_.buffer_size, n, m, gens, tensor_options_,
                                             options_.seed + 1);
}

Agent::~Agent() = default;

DdpgAgent::DdpgAgent(const NeuralNetwork &actor, const NeuralNetwork &critic,
                     const DdpgOptions &options)
    : Agent(options, actor, {critic}) {}

Td3Agent::Td3Agent(const NeuralNetwork &actor, const NeuralNetwork &critic1,
                   const NeuralNetwork &critic2, const Td3Options &options)
    : Agent(options, actor, {critic1, critic2}), td3_(options) {
    // 1. validate the TD3 options
    td3_.validate();
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

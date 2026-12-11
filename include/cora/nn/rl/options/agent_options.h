// agent_options - what DDPG and TD3 share
//
// The options both agents share: the discount factor, the soft update of the targets, the batch and
// the replay buffer, the observation noise, the exploration, and the options of the actor and the
// critic. validate() raises the errors of an invalid option.
//
// Syntax:
//           DdpgOptions o;
//           o.actor.method = SetActor{0.1, 0.5};
//           o.validate();
//
// Options:
//           gamma - the discount factor of the temporal-difference target; default: 0.99
//           tau - the rate of the soft update of the targets; default: 0.005
//           batch_size - the size of a batch; default: 64
//           buffer_size - the size of the replay buffer; default: 1000000
//           noise - the perturbation of the observations; default: radius 0.1
//           exploration - the noise of the actions; default: Ornstein-Uhlenbeck
//           actor, critic - the options of the actor and of the critic
//           seed - the seed of the exploration, the replay sampling and the attacks; default: 1
//           device - "cpu", "cuda", "cuda:1"; empty: where the actor's network is
//           threads - intra-op threads of an update on the CPU; 0: torch's own; default: 1
//           ramp_episodes - the episodes over which the exploration ramps; default: 0
//
// See also: ddpg_options.h, td3_options.h
//
// References: none (the options of a call, not a method)

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/exploration.h"
#include "cora/nn/rl/options/noise.h"

#include <cstdint>
#include <string>

namespace cora::nn::rl {
/// What DDPG and TD3 share.
struct AgentOptions {
    /// The discount factor gamma.
    double gamma = 0.99;
    /// The rate tau of the target update.
    double tau = 0.005;
    /// The size of a batch.
    int64_t batch_size = 64;
    /// The size of the replay buffer.
    int64_t buffer_size = 1000000;
    /// The noise of the exploration.
    Noise noise;
    /// The exploration.
    Exploration exploration;
    /// The options of the actor.
    ActorOptions actor;
    /// The options of the critic.
    CriticOptions critic;
    uint64_t seed = 1;       ///< exploration, replay sampling, attacks: seeded CPU generators
    std::string device = ""; ///< "cpu", "cuda", "cuda:1"; empty: where the actor's network is
    int threads = 1; ///< intra-op threads of an update on the CPU (small tensors); 0: torch's own
    /// The number of episodes over which the exploration ramps.
    int ramp_episodes = 0;

    /// Refuses invalid values of the options.
    void validate() const;
};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

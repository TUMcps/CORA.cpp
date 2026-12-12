// options - every options struct of reinforcement learning
//
// This header only includes the header of each options struct (nn/rl/options/<name>.h) and is for
// users who want them all; the library and the headers of the agents include what they use. An
// agent (DDPG, TD3) is built from a network for its actor, one or two for its critics, and options:
// the algorithm's, the actor's and the critic's, and for TD3 the target smoothing.
//
// Syntax:
//           DdpgOptions o;
//           o.actor.method = SetActor{0.1, 0.5};
//           RlTrainOptions train;
//
// See also: cora/nn/rl/agent.h, cora/nn/train/options.h, docs/nn_rl.md
//
// References: none (the headers of the options cite theirs)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

// IWYU pragma: begin_exports
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/exploration.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/nn/rl/options/rl_train_options.h"
#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/rl/options/td3_options.h"
// IWYU pragma: end_exports

// ---------------------------------------  END OF CODE  ---------------------------------------- //

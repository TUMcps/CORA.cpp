// ddpg_options - DDPG, the actor-critic agent at points, with the options both agents share
//
// The options of DDPG [1]: the options that both agents share, with no addition. The actor
// maximizes the critic and the critic regresses the temporal-difference target.
//
// Syntax:
//           DdpgOptions o;
//
// Options:
//           as AgentOptions
//
// See also: agent_options.h, td3_options.h
//
// References:
//    [1] T. Lillicrap et al. "Continuous control with deep reinforcement learning", ICLR 2016.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/options/agent_options.h"

namespace cora::nn::rl {
/// DDPG (Lillicrap et al.).
struct DdpgOptions : AgentOptions {};

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

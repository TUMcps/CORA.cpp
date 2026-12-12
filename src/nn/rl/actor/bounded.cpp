// bounded - whether the actor's actions are bounded
//
// Whether the last layer has an activation. If it has, the actions of the actor are clamped to
// [-1, 1] where they are executed; without one they are unbounded.
//
// Syntax:
//           b = actor.bounded();
//
// Inputs:
//           actor - the actor whose last layer is inspected
//
// Outputs:
//           b - true if the last layer has an activation
//
// See also: cora/nn/rl/actor.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA reads the last layer of the network in place where it clamps the actions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/rl/actor.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

bool Actor::bounded() const {
    // 1. bounded unless the output layer is the identity
    return module_->network().activations().back() != Activation::identity;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

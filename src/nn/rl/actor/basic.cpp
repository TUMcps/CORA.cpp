// basic - the small functions of Actor: accessors and shape queries
//
// See also: actor

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/actor.h"
#include "cora/nn/rl/losses.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

// ======================================  update_target  ===================================== //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// The target follows the network: tau network + (1 - tau) target.
void Actor::update_target(double tau) { soft_update(target_, module_, tau); }

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

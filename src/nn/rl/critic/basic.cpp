// basic - the small functions of Critic: accessors and shape queries
//
// See also: critic

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/losses.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

// ======================================  update_target  ===================================== //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// Moves the target network towards the critic by the factor tau.
void Critic::update_target(double tau) { soft_update(target_, module_, tau); }

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// basic - the small functions of Critic: accessors and shape queries
//
// See also: critic

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/critic.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// ======================================  update_target  ===================================== //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

void Critic::update_target(double tau) { soft_update(target_, module_, tau); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

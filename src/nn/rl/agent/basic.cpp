// basic - the small functions of Agent: accessors and shape queries
//
// See also: agent

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

// ===========================================  act  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

torch::Tensor Agent::act(const torch::Tensor &observation) const {
    // the observation on the agent's device
    return actor_->act(observation.to(tensor_options_));
}


// ==========================================  ready  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

bool Agent::ready() const { return buffer_->size() >= options_.batch_size; }


// ======================================  update_actor  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

bool Td3Agent::update_actor() const { return updates_ % td3_.policy_delay == 0; }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

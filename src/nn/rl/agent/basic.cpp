// basic - the small functions of Agent: accessors and shape queries
//
// See also: agent

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/agent.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

// ===========================================  act  ========================================== //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// The actions (N, m) of the actor at the observations (N, n): no noise, no graph.
torch::Tensor Agent::act(const torch::Tensor &observation) const {
    // the observation on the agent's device
    return actor_->act(observation.to(tensor_options_));
}


// ==========================================  ready  ========================================= //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// Whether the buffer has a batch (CORA starts to train once it has batch_size transitions).
bool Agent::ready() const { return buffer_->size() >= options_.batch_size; }


// ======================================  update_actor  ====================================== //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

/// Whether this step updates the actor: every policy_delay-th update of the critics.
bool Td3Agent::update_actor() const { return updates_ % td3_.policy_delay == 0; }

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// basic - the small functions of CtrlEnvironment: accessors and shape queries
//
// See also: environment

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/environment.h"

#include <utility>

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

// ====================================  set_set_functions  =================================== //
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

/// The functions of the set-valued steps: the reward and the collision on a reachable set.
void CtrlEnvironment::set_set_functions(SetRewardFn reward, SetCollisionFn collision) {
    set_reward_ = std::move(reward);
    set_collision_ = std::move(collision);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

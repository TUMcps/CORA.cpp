// basic - the small functions of ReplayBuffer: accessors and shape queries
//
// See also: replay_buffer

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/replay_buffer.h"

namespace cora::nn::rl {


// ===========================================  MAIN  =========================================== //

// ==========================================  reset  ========================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

/// Empties the buffer (CORA's resetBuffer).
void ReplayBuffer::reset() {
    size_ = position_ = 0;
    visual_episode_.clear();
    visual_data_.clear();
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_options_agent_options_validate_torch - the checks of the options of an agent
//
// The defaults pass; gamma out of [0, 1], a batch larger than the buffer and a set-based critic
// with a point actor are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the typed options; CORA checks its options in validateRLoptions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "testing.h"

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    AgentOptions o;
    o.validate();
    AgentOptions far = o;
    far.gamma = 2.0;
    check(raises([&] { far.validate(); }, Error::out_of_domain), "gamma out of [0, 1]");
    // the sizes and the methods
    AgentOptions big = o;
    big.batch_size = big.buffer_size + 1;
    check(raises([&] { big.validate(); }, Error::out_of_domain), "a batch larger than the buffer");
    AgentOptions mixed = o;
    mixed.critic.method = SetCritic{};
    check(raises([&] { mixed.validate(); }, Error::wrong_field_value),
          "a set-based critic needs a set-based actor");
    {
        ChecksScope off(false);
        o.validate();
        check(true, "the defaults with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

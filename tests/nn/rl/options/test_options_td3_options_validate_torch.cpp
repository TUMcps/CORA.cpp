// test_options_td3_options_validate_torch - the checks of the options of TD3
//
// The defaults pass; a policy delay of 0 and the checks of AgentOptions are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the typed options; CORA checks its options in validateRLoptions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/options/td3_options.h"
#include "testing.h"

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    Td3Options o;
    o.validate();
    Td3Options none = o;
    none.policy_delay = 0;
    check(raises([&] { none.validate(); }, Error::out_of_domain), "a policy delay of 0");
    // the checks of AgentOptions too
    Td3Options far = o;
    far.tau = -1.0;
    check(raises([&] { far.validate(); }, Error::out_of_domain), "tau out of [0, 1]");
    {
        ChecksScope off(false);
        o.validate();
        check(true, "the defaults with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_options_rl_train_options_validate_torch - the checks of the options of a training
//
// The defaults pass; no episodes and a negative early stop are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the typed options; CORA checks its options in validateRLoptions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/options/rl_train_options.h"
#include "testing.h"

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    RlTrainOptions o;
    o.validate();
    RlTrainOptions none = o;
    none.episodes = 0;
    check(raises([&] { none.validate(); }, Error::out_of_domain), "no episodes");
    // a negative early stop
    RlTrainOptions early = o;
    early.early_stop = -1.0;
    check(raises([&] { early.validate(); }, Error::out_of_domain), "a negative early stop");
    {
        ChecksScope off(false);
        o.validate();
        check(true, "the defaults with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

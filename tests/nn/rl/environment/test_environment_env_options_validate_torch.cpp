// test_environment_env_options_validate_torch - the checks of the options of an environment
//
// Options in their range pass; an interval of another size, an empty interval and a sampling
// coarser than the control step are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the typed options of the environment; CORA checks its options in validateRLoptions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/environment.h"
#include "testing.h"

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    EnvOptions o;
    o.x0_inf = {-1.0, 0.0};
    o.x0_sup = {1.0, 0.0};
    o.validate(2);
    check(raises([&] { o.validate(3); }, Error::dimension_mismatch), "an interval of another size");
    // each field out of its range
    EnvOptions empty = o;
    empty.x0_inf = {2.0, 0.0};
    check(raises([&] { empty.validate(2); }, Error::wrong_value), "an empty interval");
    EnvOptions coarse = o;
    coarse.time_step = 1.0;
    check(raises([&] { coarse.validate(2); }, Error::out_of_domain), "a sampling coarser than dt");
    {
        ChecksScope off(false);
        o.validate(2);
        check(true, "valid options with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

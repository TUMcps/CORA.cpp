// test_losses_td_target_torch - the temporal-difference targets
//
// The target is r + (1 - done) gamma q; values that are no column of the rows are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: td_target has no CORA original (CORA computes the targets in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/losses.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    const torch::Tensor r = torch::tensor({1.0, 2.0}, rl_test::cpu64());
    const torch::Tensor d = torch::tensor({0.0, 1.0}, rl_test::cpu64());
    const torch::Tensor q = torch::tensor({{10.0}, {10.0}}, rl_test::cpu64());
    // a terminal row has no future
    check(torch::equal(td_target(r, d, q, 0.5), torch::tensor({{6.0}, {2.0}}, rl_test::cpu64())),
          "r + (1 - done) gamma q");
    check(raises([&] { td_target(r, d, torch::ones({2}, rl_test::cpu64()), 0.5); },
                 Error::dimension_mismatch),
          "values are a column");
    {
        ChecksScope off(false);
        check(td_target(r, d, q, 0.5).size(0) == 2, "the targets with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

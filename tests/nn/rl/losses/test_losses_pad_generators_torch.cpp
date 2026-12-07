// test_losses_pad_generators_torch - generators padded to a number of rows
//
// Fewer rows are padded with zero rows, more are cut; generators that are no batch of matrices
// are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: pad_generators has no CORA original (CORA pads in place)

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
    const torch::Tensor G = torch::ones({2, 3, 4}, rl_test::cpu64());
    const torch::Tensor P = pad_generators(G, 5);
    // zero rows below, the rows kept
    check(P.size(1) == 5 && P.slice(1, 0, 3).equal(G) &&
              P.slice(1, 3, 5).abs().sum().item<double>() == 0,
          "zero rows pad the generators");
    check(pad_generators(G, 2).size(1) == 2, "more rows are cut");
    check(raises([&] { pad_generators(torch::ones({3, 4}, rl_test::cpu64()), 5); },
                 Error::dimension_mismatch),
          "a matrix is no batch of generators");
    {
        ChecksScope off(false);
        check(pad_generators(G, 4).size(1) == 4, "a padding with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

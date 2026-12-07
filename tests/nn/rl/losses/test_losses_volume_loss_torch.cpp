// test_losses_volume_loss_torch - the volume loss of generators
//
// The loss is the mean over the batch of the sum of log(2 r) over the outputs, 0 for a point;
// generators that are no batch of matrices are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: volume_loss has no CORA original (CORA computes the size term in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/losses.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdlib>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    const torch::Tensor G = torch::tensor({{{1.0, 0.0}, {0.5, 0.0}}}, rl_test::cpu64());
    // r = (1.5, 0): log 3 for the first output, 0 for the point
    check(std::abs(volume_loss(G).item<double>() - std::log(3.0)) < 1e-14,
          "log(2 r) of the radius, 0 for a point");
    check(raises([&] { volume_loss(torch::ones({2, 2}, rl_test::cpu64())); },
                 Error::dimension_mismatch),
          "a matrix is no batch of generators");
    {
        ChecksScope off(false);
        check(std::isfinite(volume_loss(G).item<double>()), "the loss with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

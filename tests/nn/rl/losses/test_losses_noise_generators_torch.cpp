// test_losses_noise_generators_torch - the generators of the noise ball
//
// A radius gives radius times the identity for every zonotope, generators (n, q) their
// transpose; generators of another size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: noise_generators has no CORA original (CORA builds the noise in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/noise.h"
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
    Noise noise;
    noise.radius = 0.2;
    const torch::Tensor G = noise_generators(noise, 2, 3, rl_test::cpu64());
    // radius times the identity, per zonotope
    check(G.size(0) == 3 && torch::equal(G[2], 0.2 * torch::eye(2, rl_test::cpu64())),
          "a radius is a box");
    Noise box;
    box.generators =
        from_torch(torch::tensor({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}}, rl_test::cpu64()));
    const torch::Tensor H = noise_generators(box, 2, 1, rl_test::cpu64());
    check(H.size(1) == 3 && H[0][2][1].item<double>() == 6.0, "generators are the rows' transpose");
    check(raises([&] { noise_generators(box, 3, 1, rl_test::cpu64()); }, Error::dimension_mismatch),
          "generators of another size are refused");
    {
        ChecksScope off(false);
        check(noise_generators(noise, 2, 1, rl_test::cpu64()).size(1) == 2,
              "the generators with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

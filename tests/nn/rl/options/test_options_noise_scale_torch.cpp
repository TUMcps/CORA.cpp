// test_options_noise_scale_torch - the scale of a noise ball
//
// The scale of a radius is the radius, of generators the mean over the rows of the sum of the
// absolute generators.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Noise::scale has no CORA original (CORA divides by the noise in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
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
    Noise ball;
    ball.radius = 0.3;
    Noise zonotope;
    zonotope.generators = from_torch(torch::tensor({{1.0, -2.0}, {3.0, 4.0}}, rl_test::cpu64()));
    // the radius, or the mean row sum (3 + 7) / 2
    check(ball.scale() == 0.3 && zonotope.scale() == 5.0, "the radius, or the mean row sum");
    {
        ChecksScope off(false);
        check(zonotope.scale() == 5.0, "the same with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

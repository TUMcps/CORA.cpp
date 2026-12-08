// test_losses_soft_update_torch - the soft update of a target network
//
// tau 1 copies the network, tau 0.5 meets it halfway; tau out of [0, 1] is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: soft_update has no CORA original (CORA moves the target's weights in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/train/module.h"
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
    NeuralNetworkModule source(rl_test::small_actor(2, 1, 2)),
        target(rl_test::small_actor(2, 1, 9));
    const torch::Tensor s = source->parameters().front().detach().clone();
    const torch::Tensor t = target->parameters().front().detach().clone();
    soft_update(target, source, 0.5);
    // halfway between
    check(torch::allclose(target->parameters().front(), 0.5 * (s + t)), "tau 0.5 meets halfway");
    soft_update(target, source, 1.0);
    check(torch::equal(target->parameters().front(), s), "tau 1 copies the network");
    check(raises([&] { soft_update(target, source, 2.0); }, Error::wrong_value),
          "tau out of [0, 1]");
    {
        ChecksScope off(false);
        soft_update(target, source, 0.0);
        check(torch::equal(target->parameters().front(), s), "tau 0 with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

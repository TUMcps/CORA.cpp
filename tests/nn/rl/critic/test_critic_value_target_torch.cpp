// test_critic_value_target_torch - the values of a critic's target network
//
// A new critic's target is a copy of its network; a soft update of tau 0 leaves it; inputs of
// another size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Critic::value_target has no CORA original (CORA evaluates the target in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/critic.h"
#include "cora/nn/rl/options/critic_options.h"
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
    Critic critic(rl_test::small_critic(3), CriticOptions{}, rl_test::cpu64());
    torch::manual_seed(4);
    const torch::Tensor s = torch::rand({5, 2}, rl_test::cpu64()),
                        a = torch::rand({5, 1}, rl_test::cpu64());
    // the target starts as a copy of the network
    check(torch::equal(critic.value_target(s, a), critic.value(s, a)),
          "the target starts as the network");
    const torch::Tensor before = critic.value_target(s, a);
    {
        torch::NoGradGuard no_grad;
        for (torch::Tensor &p : critic.module()->parameters()) {
            p.add_(0.5);
        }
    }
    critic.update_target(0.0);
    check(torch::equal(critic.value_target(s, a), before),
          "a soft update of tau 0 keeps the target");
    check(raises([&] { critic.value_target(torch::rand({5, 3}, rl_test::cpu64()), a); },
                 Error::dimension_mismatch),
          "a state of another size is refused");
    {
        ChecksScope off(false);
        check(critic.value_target(s, a).size(0) == 5, "a call with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

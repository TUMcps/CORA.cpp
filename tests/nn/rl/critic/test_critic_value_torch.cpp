// test_critic_value_torch - the values of a critic
//
// The values are the network's at the states and actions side by side, without a graph; inputs
// of another size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Critic::value has no CORA original (CORA evaluates the network in place)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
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
    const torch::Tensor q = critic.value(s, a);
    const torch::Tensor want =
        to_torch(critic.network().evaluate(from_torch(torch::cat({s, a}, 1)))).detach();
    // the network at the state and the action
    check(q.size(0) == 5 && q.size(1) == 1 && !q.requires_grad() && torch::allclose(q, want),
          "the values are the network's at (state, action)");
    check(raises([&] { critic.value(s, torch::rand({5, 2}, rl_test::cpu64())); },
                 Error::dimension_mismatch),
          "an action of another size is refused");
    {
        ChecksScope off(false);
        check(torch::equal(critic.value(s, a), q), "the same values with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// test_agent_explore_torch - the action executed while training
//
// Without noise the action is the actor's, with noise it moves by the noise and stays in
// [-1, 1] (the actor is bounded); noise of another size is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/agent.h"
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
    DdpgAgent agent(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::small_options());

    torch::manual_seed(4);
    const torch::Tensor x = torch::rand({3, 2}, rl_test::cpu64());
    const torch::Tensor e = torch::ones({3, 1}, rl_test::cpu64());
    // no noise: the actor's action
    check(torch::allclose(agent.explore(x, e, 0.0), agent.act(x)), "without noise, the actor's");
    const torch::Tensor a = agent.explore(x, e, 5.0);
    check((a <= 1.0).all().item<bool>() && (a >= -1.0).all().item<bool>() &&
              !torch::allclose(a, agent.act(x)),
          "with noise the action moves and stays in [-1, 1]");
    check(raises([&] { agent.explore(x, torch::ones({3, 2}, rl_test::cpu64()), 1.0); },
                 Error::dimension_mismatch),
          "noise of another size is refused");
    {
        ChecksScope off(false);
        check(agent.explore(x, e, 0.1).size(0) == 3, "an action with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

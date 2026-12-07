// test_agent_next_exploration_torch - the exploration noise of an agent
//
// The noise has the shape of the previous one and comes from the agent's seed: two agents of
// one seed draw the same noise; a previous noise of another size is refused.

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

    DdpgAgent twin(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::small_options());
    const torch::Tensor zero = torch::zeros({4, 1}, rl_test::cpu64());
    const torch::Tensor e = agent.next_exploration(zero);
    // the seed fixes the noise
    check(e.size(0) == 4 && e.size(1) == 1 && torch::equal(e, twin.next_exploration(zero)) &&
              e.abs().sum().item<double>() > 0,
          "the seed fixes the noise");
    check(raises([&] { agent.next_exploration(torch::zeros({4, 2}, rl_test::cpu64())); },
                 Error::dimension_mismatch),
          "a noise of another size is refused");
    {
        ChecksScope off(false);
        check(agent.next_exploration(e).size(0) == 4, "the next noise with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

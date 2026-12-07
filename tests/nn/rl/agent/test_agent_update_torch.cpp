// test_agent_update_torch - one training step of an agent
//
// With a batch in the buffer a step moves the critic and the actor and records finite losses;
// an agent without a batch cannot step.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m
// CORA: nn/rl/agents/agentTD3.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <cmath>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    DdpgAgent agent(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::small_options());

    check(raises([&] { agent.update(); }, Error::wrong_value), "no step without a batch");
    const ReplayTransition t = rl_test::transitions(8, 2, 1);
    agent.observe(t.state, t.action, t.reward, t.next_state, t.terminated);
    const torch::Tensor w = agent.critic().module()->parameters().front().detach().clone();
    const UpdateResult u = agent.update();
    // the critic moved and the losses are finite
    check(u.actor_updated && std::isfinite(u.critic_center.item<double>()) &&
              !torch::equal(agent.critic().module()->parameters().front(), w),
          "a step moves the networks");
    {
        ChecksScope off(false);
        check(std::isfinite(agent.update().actor_center.item<double>()),
              "a step with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

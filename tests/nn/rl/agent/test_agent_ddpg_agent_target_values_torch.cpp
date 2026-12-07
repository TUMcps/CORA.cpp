// test_agent_ddpg_agent_target_values_torch - the targets of DDPG
//
// The target is r + (1 - done) gamma Q'(s', pi'(s')) of the target networks; next states of
// another size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentDDPG.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/replay_buffer.h"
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

    Batch b = rl_test::transitions(5, 2, 1);
    b.terminated = torch::tensor({0.0, 1.0, 0.0, 1.0, 0.0}, rl_test::cpu64());
    const torch::Tensor q =
        agent.critic().value_target(b.next_state, agent.actor().act_target(b.next_state));
    const torch::Tensor want = b.reward.unsqueeze(1) + (1.0 - b.terminated.unsqueeze(1)) * 0.9 * q;
    // r + (1 - done) gamma Q'
    check(torch::allclose(agent.target_values(b), want), "the targets of the target networks");
    Batch wrong = b;
    wrong.next_state = torch::zeros({5, 3}, rl_test::cpu64());
    check(raises([&] { agent.target_values(wrong); }, Error::dimension_mismatch),
          "next states of another size are refused");
    {
        ChecksScope off(false);
        check(torch::allclose(agent.target_values(b), want), "the same with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

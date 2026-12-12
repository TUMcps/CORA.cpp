// test_agent_td3_agent_target_values_torch - the targets of TD3
//
// Without smoothing noise the target is r + (1 - done) gamma min(Q1', Q2') at the target actor's
// action; next states of another size are refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/agentTD3.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/td3_options.h"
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
    Td3Options o;
    static_cast<AgentOptions &>(o) = rl_test::small_options();
    o.target_noise = 0.0;
    Td3Agent agent(rl_test::small_actor(2, 1), rl_test::small_critic(3),
                   rl_test::small_critic(3, 5), o);
    const Batch b = rl_test::transitions(5, 2, 1);
    const torch::Tensor a = agent.actor().act_target(b.next_state);
    const torch::Tensor q = torch::min(agent.critic(0).value_target(b.next_state, a),
                                       agent.critic(1).value_target(b.next_state, a));
    // the smaller of the two target critics
    check(torch::allclose(agent.target_values(b), b.reward.unsqueeze(1) + 0.9 * q),
          "the smaller of the two target critics");
    Batch wrong = b;
    wrong.next_state = torch::zeros({5, 1}, rl_test::cpu64());
    check(raises([&] { agent.target_values(wrong); }, Error::dimension_mismatch),
          "next states of another size are refused");
    {
        ChecksScope off(false);
        check(agent.target_values(b).size(0) == 5, "the targets with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

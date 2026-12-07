// test_agent_observe_torch - storing transitions of an agent
//
// Observed transitions fill the buffer; a set-based agent stores the generators of the action
// sets; a transition whose parts have different rows is refused.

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

    const ReplayTransition t = rl_test::transitions(3, 2, 1);
    agent.observe(t.state, t.action, t.reward, t.next_state, t.terminated);
    check(agent.buffer().size() == 3, "three transitions are stored");
    DdpgAgent set(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::set_options());
    set.observe(t.state, t.action, t.reward, t.next_state, t.terminated);
    // the set-based critic's buffer has the generators
    check(set.buffer().size() == 3 && set.buffer().sample(2).action_gens.defined(),
          "a set-based agent stores the generators of the action sets");
    check(raises(
              [&] {
                  agent.observe(t.state, t.action, t.reward.slice(0, 0, 2), t.next_state,
                                t.terminated);
              },
              Error::dimension_mismatch),
          "parts of different rows are refused");
    {
        ChecksScope off(false);
        agent.observe(t.state, t.action, t.reward, t.next_state, t.terminated);
        check(agent.buffer().size() == 6, "transitions with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

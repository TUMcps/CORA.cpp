// test_agent_act_set_torch - the action sets of a set-based agent
//
// The action set of an observation over the noise ball holds the action at the observation; a
// point actor has no action set.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: Agent::act_set has no CORA original (CORA propagates the set where it stores it)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/losses.h"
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
    DdpgAgent agent(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::set_options());

    torch::manual_seed(4);
    const torch::Tensor x = torch::rand({3, 2}, rl_test::cpu64());
    const SetValue A = agent.act_set(x);
    // the action at the center lies in the set
    const torch::Tensor radius = A.G.abs().sum(1) + 1e-9;
    check(A.c.size(0) == 3 && A.G.size(2) == 1 &&
              ((agent.act(x) - A.c).abs() <= radius).all().item<bool>(),
          "the action set holds the action");
    DdpgAgent point(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::small_options());
    check(raises([&] { point.act_set(x); }, Error::wrong_field_value), "a point actor has no set");
    {
        ChecksScope off(false);
        check(agent.act_set(x).c.size(0) == 3, "the sets with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

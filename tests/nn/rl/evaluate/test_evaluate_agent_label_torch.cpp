// test_evaluate_agent_label_torch - the labels of agents in CORA's plots
//
// A point agent is PA-PC, a set-based one SA-SC-omega=0.5 by default, an adversarial one is
// named by its attack; an attack of no known kind is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: agent_label has no CORA original (CORA writes the labels in compareAgents)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/evaluate.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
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
    DdpgOptions o = rl_test::small_options();
    DdpgAgent point(rl_test::small_actor(2, 1), rl_test::small_critic(3), o);
    DdpgAgent set(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::set_options());
    AttackActor attack;
    attack.kind = AttackActor::Kind::grad;
    o.actor.method = attack;
    DdpgAgent grad(rl_test::small_actor(2, 1), rl_test::small_critic(3), o);
    // the labels of CORA's plots
    check(agent_label(point) == "PA-PC" && agent_label(set) == "SA-SC-omega=0.5" &&
              agent_label(grad) == "Grad",
          "the labels of CORA's plots");
    attack.kind = static_cast<AttackActor::Kind>(9);
    o.actor.method = attack;
    DdpgAgent unknown(rl_test::small_actor(2, 1), rl_test::small_critic(3), o);
    check(raises([&] { agent_label(unknown); }, Error::wrong_value), "an unknown attack");
    {
        ChecksScope off(false);
        check(agent_label(point) == "PA-PC", "a label with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

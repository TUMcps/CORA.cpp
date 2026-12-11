// test_agent_train_torch - the training of an agent in an environment
//
// Two episodes record two returns and losses and fill the buffer; an environment of other sizes
// and options out of range are refused.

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
#include "cora/nn/rl/options/rl_train_options.h"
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
    DdpgAgent agent(rl_test::small_actor(1, 1), rl_test::small_critic(2), rl_test::small_options());
    rl_test::LineEnv env("cpu", 2);
    RlTrainOptions o;
    o.episodes = 2;
    const RlHistory h = agent.train(env, o);
    // one record per episode
    check(h.reward.size() == 2 && h.critic_center.size() == 2 && agent.buffer().size() == 40 &&
              std::isfinite(h.critic_center.back()),
          "two episodes, two records");
    DdpgAgent wide(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::small_options());
    check(raises([&] { wide.train(env, o); }, Error::dimension_mismatch),
          "an environment of other sizes is refused");
    RlTrainOptions none;
    none.episodes = 0;
    check(raises([&] { agent.train(env, none); }, Error::out_of_domain), "no episodes");
    {
        ChecksScope off(false);
        check(agent.train(env, o).reward.size() == 2, "a training with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

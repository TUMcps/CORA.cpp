// test_evaluate_evaluate_agents_statistically_torch - the statistics of agents over seeds
//
// Two seeds of one agent: the mean of their returns and learning curves, a confidence interval
// of 0 for equal returns; a history missing for a seed is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/functions/evaluateAgentsStatistically.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <vector>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    DdpgAgent agent(rl_test::small_actor(2, 1), rl_test::small_critic(3), rl_test::small_options());
    CtrlEnvironment env = rl_test::quad_env();
    RlHistory h1, h2;
    h1.reward = {1.0, 3.0}, h1.q0 = {0.0, 0.0};
    h2.reward = {3.0, 5.0}, h2.q0 = {0.0, 0.0};
    const Statistics s =
        evaluate_agents_statistically({{&agent}, {&agent}}, {{h1}, {h2}}, env, {0.0});
    // the same agent twice: no spread of its returns, the mean of the curves
    check(s.labels.size() == 1 && s.conf_reward[0][0] == 0.0 &&
              s.mean_learn_reward[0] == std::vector<double>({2.0, 4.0}) &&
              s.conf_learn_reward[0][0] > 0,
          "the means and intervals over the seeds");
    check(raises([&] { evaluate_agents_statistically({{&agent}, {&agent}}, {{h1}}, env, {0.0}); },
                 Error::dimension_mismatch),
          "one history per seed");
    {
        ChecksScope off(false);
        check(evaluate_agents_statistically({{&agent}}, {{h1}}, env, {0.0}).mean_reward.size() == 1,
              "the statistics with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

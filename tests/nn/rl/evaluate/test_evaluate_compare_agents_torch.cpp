// test_evaluate_compare_agents_torch - the evaluations of agents over perturbations
//
// Every agent at every perturbation: its label and the returns of its benchmark; a negative
// perturbation is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/functions/compareAgents.m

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
    const Comparison c = compare_agents({&agent}, env, {0.0, 0.01});
    // one row per agent, one column per perturbation
    check(c.labels == std::vector<std::string>({"PA-PC"}) && c.reward[0].size() == 2 &&
              c.reward[0][1] == benchmark(agent, env, 0.01).reward,
          "the returns of the benchmarks");
    check(raises([&] { compare_agents({&agent}, env, {-1.0}); }, Error::out_of_domain),
          "a negative perturbation is refused");
    {
        ChecksScope off(false);
        check(compare_agents({&agent}, env, {0.0}).reward.size() == 1, "with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

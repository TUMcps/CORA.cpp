// test_evaluate_benchmark_torch - the evaluations of an agent
//
// The set-based run and the two attacked runs give finite returns no better than the best
// reward 0; a negative perturbation is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/benchmark.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"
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
    CtrlEnvironment env = rl_test::quad_env();
    const BenchmarkResult r = benchmark(agent, env, 0.01);
    // the rewards are negative distances
    check(std::isfinite(r.reward) && r.reward <= 0 && r.reward_adv_naive <= 0 &&
              r.reward_adv_grad <= 0 && !r.reach.time_point.empty(),
          "the three returns and the reachable set");
    check(raises([&] { benchmark(agent, env, -0.1); }, Error::out_of_domain),
          "a negative perturbation is refused");
    {
        ChecksScope off(false);
        check(std::isfinite(benchmark(agent, env, 0.0).reward), "a benchmark with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

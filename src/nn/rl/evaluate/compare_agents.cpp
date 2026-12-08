// compare_agents - the evaluations of agents over perturbations
//
// Every agent's benchmark at every perturbation: the three returns and whether the reachability
// analysis failed. A failed analysis leaves the reward at the value -1e8, so the failure is
// reported apart from the returns.
//
// Syntax:
//           Comparison c = compare_agents(agents, env, perturbation);
//           Comparison c = compare_agents(agents, env, perturbation, initial);
//
// Inputs:
//           agents - the agents
//           env - the CtrlEnvironment
//           perturbation - the radii
//           initial - how the episodes start; optional
//
// Outputs:
//           c - the labels and the returns [agent][perturbation]
//
// See also: benchmark, evaluate_agents_statistically, cora/nn/rl/evaluate.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Manuel Wendl
// CORA: nn/rl/functions/compareAgents.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"

#include <vector>


namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The agent's label and its evaluation against every perturbation, added to the comparison.
void aux_add_agent(Comparison &out, const Agent &agent, CtrlEnvironment &env,
                   const std::vector<double> &perturbation, EnvOptions::Initial initial) {
    out.labels.push_back(agent_label(agent));
    std::vector<double> reward, naive, grad;
    std::vector<bool> failed;
    for (const double epsilon : perturbation) {
        const BenchmarkResult r = benchmark(agent, env, epsilon, initial);
        reward.push_back(r.reward);
        failed.push_back(r.failed);
        naive.push_back(r.reward_adv_naive);
        grad.push_back(r.reward_adv_grad);
    }
    out.reward.push_back(reward);
    out.failed.push_back(failed);
    out.reward_adv_naive.push_back(naive);
    out.reward_adv_grad.push_back(grad);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Comparison compare_agents(const std::vector<const Agent *> &agents, CtrlEnvironment &env,
                          const std::vector<double> &perturbation, EnvOptions::Initial initial) {
    // check inputs
    InputChecks checks;

    // 1. the comparison
    Comparison out;
    // 2. the perturbations of the evaluations
    out.perturbation = perturbation;
    // 3. every agent against every perturbation
    for (const Agent *agent : agents) {
        aux_add_agent(out, *agent, env, perturbation, initial);
    }
    // 4. the comparison
    return out;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

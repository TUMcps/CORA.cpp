// evaluate - the evaluation of trained agents: the set-based benchmark, comparisons over seeds
//
// benchmark() runs an agent on a control environment against a perturbation of its observations of
// radius epsilon three ways: set-based (every step's observation is the set of
// the states plus the noise ball, the actor maps it to an action set, the environment's reachable
// set follows: the return is a lower bound of the worst case), and at points under the naive and
// the gradient attack. compare_agents() runs it for agents and perturbations; evaluate_agents_
// statistically() for agents trained with several seeds: the mean over the seeds and its 0.95
// confidence interval. The figures are the programs' (the tables here are the data they plot).
//
// Syntax:
//           BenchmarkResult r = benchmark(agent, env, 0.05, EnvOptions::Initial::inf);
//           Comparison c = compare_agents({&a, &b}, env, {0, 0.05, 0.1});
//
// Inputs:
//           agent - a trained Agent
//           env - a CtrlEnvironment with its set functions
//           perturbation - the radius of the noise ball
//           initial - how episodes start
//
// Outputs:
//           r - r.reward, the lower bound of the return; r.reward_adv_naive and r.reward_adv_grad,
//             the returns under the attacks; r.reach, the reachable set of the run
//           c - the rewards [agent][perturbation] of the three evaluations
//
// See also: cora/nn/rl/agent.h, cora/nn/rl/environment.h, docs/nn_rl.md
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/benchmark.m
// CORA: nn/rl/functions/compareAgents.m
// CORA: nn/rl/functions/evaluateAgentsStatistically.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"

#include <string>
#include <vector>

namespace cora::nn::rl {

/// The result of the benchmark of one agent.
struct BenchmarkResult {
    /// The reachable set of the run.
    dynamics::ReachSet<> reach;
    /// The reward of the run.
    double reward = 0.0;
    /// The reward against the naive adversary.
    double reward_adv_naive = 0.0;
    /// The reward against the gradient adversary.
    double reward_adv_grad = 0.0;
    /// the reachability analysis of a step failed: `reward` then holds -1e8 for that step
    bool failed = false;
};

/// The three evaluations of the agent against the perturbation, from the initial states `initial`.
BenchmarkResult benchmark(const Agent &agent, CtrlEnvironment &env, double perturbation,
                          EnvOptions::Initial initial = EnvOptions::Initial::inf);

/// The name that the plots give an agent's training: PA-PC, Random, Extreme, Naive, Grad, SA-PC,
/// SA-SC-omega=0, SA-SC-omega=0.5 (point or set actor, point or set critic).
std::string agent_label(const Agent &agent);

/// The rewards [agent][perturbation] of the three evaluations, and whether the reachability
/// analysis of the first failed there (then its reward holds -1e8: report it apart).
struct Comparison {
    /// The labels of the agents.
    std::vector<std::string> labels;
    /// The perturbation sizes.
    std::vector<double> perturbation;
    /// The reward of each agent at each perturbation.
    std::vector<std::vector<double>> reward;
    /// The reward against the naive adversary.
    std::vector<std::vector<double>> reward_adv_naive;
    /// The reward against the gradient adversary.
    std::vector<std::vector<double>> reward_adv_grad;
    /// Whether each run failed.
    std::vector<std::vector<bool>> failed;
};

/// Compares agents on an environment.
Comparison compare_agents(const std::vector<const Agent *> &agents, CtrlEnvironment &env,
                          const std::vector<double> &perturbation,
                          EnvOptions::Initial initial = EnvOptions::Initial::inf);

/// The mean over the seeds [agent][perturbation] and the half-width of its 0.95 confidence
/// interval (tinv(.95, seeds - 1) std / sqrt(seeds)); the mean learning curves
/// [agent][episode].
struct Statistics {
    /// The labels of the agents.
    std::vector<std::string> labels;
    /// The perturbation sizes.
    std::vector<double> perturbation;
    /// The mean reward of each agent.
    std::vector<std::vector<double>> mean_reward;
    /// The confidence interval of the reward.
    std::vector<std::vector<double>> conf_reward;
    /// The mean reward against the naive adversary.
    std::vector<std::vector<double>> mean_naive;
    /// The confidence interval against the naive adversary.
    std::vector<std::vector<double>> conf_naive;
    /// The mean reward against the gradient adversary.
    std::vector<std::vector<double>> mean_grad;
    /// The confidence interval against the gradient adversary.
    std::vector<std::vector<double>> conf_grad;
    /// The mean reward of the set-based learner.
    std::vector<std::vector<double>> mean_learn_reward;
    /// The confidence interval of the reward of the set-based learner.
    std::vector<std::vector<double>> conf_learn_reward;
    /// The mean initial value of the set-based learner.
    std::vector<std::vector<double>> mean_learn_q0;
};
/// `agents[seed][k]` is agent k of the seed, `histories[seed][k]` its training history.
Statistics evaluate_agents_statistically(const std::vector<std::vector<const Agent *>> &agents,
                                         const std::vector<std::vector<RlHistory>> &histories,
                                         CtrlEnvironment &env,
                                         const std::vector<double> &perturbation,
                                         EnvOptions::Initial initial = EnvOptions::Initial::inf);

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

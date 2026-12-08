// evaluate_agents_statistically - the statistics of agents over seeds
//
// The mean over the seeds [agent][perturbation] and the half-width of its 0.95 confidence
// interval (the 0.95 quantile of Student's t with seeds - 1 degrees of freedom times std /
// sqrt(seeds)) of the three evaluations, and the
// mean learning curves [agent][episode].
//
// Syntax:
//           s = evaluate_agents_statistically(agents, histories, env, perturbation);
//           s = evaluate_agents_statistically(agents, histories, env, perturbation, initial);
//
// Inputs:
//           agents - agents[seed][k], agent k of the seed
//           histories - their training histories
//           env - the CtrlEnvironment
//           perturbation - the radii
//           initial - how the episodes start; optional
//
// Outputs:
//           s - the means and the confidence intervals
//
// See also: compare_agents, cora/nn/rl/evaluate.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/functions/evaluateAgentsStatistically.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"

#include "cora/global/error.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The 0.95 quantile of Student's t distribution with df degrees of freedom (MATLAB's tinv(.95,
/// df)).
double aux_tinv95(int64_t df) {
    static const double table[] = {6.3138, 2.9200, 2.3534, 2.1318, 2.0150, 1.9432, 1.8946, 1.8595,
                                   1.8331, 1.8125, 1.7959, 1.7823, 1.7709, 1.7613, 1.7531, 1.7459,
                                   1.7396, 1.7341, 1.7291, 1.7247, 1.7207, 1.7171, 1.7139, 1.7109,
                                   1.7081, 1.7056, 1.7033, 1.7011, 1.6991, 1.6973};
    if (df < 1) {
        return 0.0;
    }
    if (df <= 30) {
        return table[df - 1];
    }
    // beyond the table: the normal quantile with the first Cornish-Fisher correction
    const double z = 1.6448536269514722;
    return z + (z * z * z + z) / (4.0 * double(df));
}

/// The mean over the rows and the half-width of the 0.95 interval of every column.
void aux_mean_conf(const std::vector<std::vector<double>> &rows, std::vector<double> &mean,
                   std::vector<double> &conf) {
    const std::size_t seeds = rows.size(), width = rows.front().size();
    mean.assign(width, 0.0);
    conf.assign(width, 0.0);
    for (std::size_t j = 0; j < width; ++j) {
        double sum = 0.0, square = 0.0;
        for (const auto &row : rows) {
            sum += row[j];
        }
        const double mu = sum / double(seeds);
        for (const auto &row : rows) {
            square += (row[j] - mu) * (row[j] - mu);
        }
        // MATLAB's std (N - 1) and tinv(.95, seeds - 1)
        const double deviation = seeds > 1 ? std::sqrt(square / double(seeds - 1)) : 0.0;
        mean[j] = mu;
        conf[j] = aux_tinv95(int64_t(seeds) - 1) * deviation / std::sqrt(double(seeds));
    }
}

/// The statistics of the k-th agent over the seeds: the means and the intervals of its evaluations
/// ([seed][perturbation]) and of its learning ([seed][episode]).
void aux_add_agent(Statistics &out, const std::vector<std::vector<const Agent *>> &agents,
                   const std::vector<std::vector<RlHistory>> &histories, std::size_t k,
                   CtrlEnvironment &env, const std::vector<double> &perturbation,
                   EnvOptions::Initial initial) {
    out.labels.push_back(agent_label(*agents.front()[k]));
    // [seed][perturbation] of the three evaluations and [seed][episode] of the learning
    std::vector<std::vector<double>> reward, naive, grad, learn, q0;
    for (std::size_t s = 0; s < agents.size(); ++s) {
        const Comparison c = compare_agents({agents[s][k]}, env, perturbation, initial);
        reward.push_back(c.reward[0]);
        naive.push_back(c.reward_adv_naive[0]);
        grad.push_back(c.reward_adv_grad[0]);
        learn.push_back(histories[s][k].reward);
        q0.push_back(histories[s][k].q0);
    }
    // the mean and the interval over the seeds
    std::vector<double> mean, conf, ignored;
    aux_mean_conf(reward, mean, conf);
    out.mean_reward.push_back(mean), out.conf_reward.push_back(conf);
    aux_mean_conf(naive, mean, conf);
    out.mean_naive.push_back(mean), out.conf_naive.push_back(conf);
    aux_mean_conf(grad, mean, conf);
    out.mean_grad.push_back(mean), out.conf_grad.push_back(conf);
    aux_mean_conf(learn, mean, conf);
    out.mean_learn_reward.push_back(mean), out.conf_learn_reward.push_back(conf);
    aux_mean_conf(q0, mean, ignored);
    out.mean_learn_q0.push_back(mean);
}

/// Raises if there is no agent or not one history per agent.
void aux_check_histories(const std::vector<std::vector<const Agent *>> &agents,
                         const std::vector<std::vector<RlHistory>> &histories) {
    if (!(!agents.empty() && agents.size() == histories.size())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("evaluate_agents_statistically: one history per agent"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Statistics evaluate_agents_statistically(const std::vector<std::vector<const Agent *>> &agents,
                                         const std::vector<std::vector<RlHistory>> &histories,
                                         CtrlEnvironment &env,
                                         const std::vector<double> &perturbation,
                                         EnvOptions::Initial initial) {
    // check inputs
    InputChecks checks;

    // 1. fail without one history per agent
    aux_check_histories(agents, histories);
    // 2. the statistics
    Statistics out;
    // 3. the perturbations of the evaluations
    out.perturbation = perturbation;
    // 4. the statistics of each agent over the seeds
    for (std::size_t k = 0; k < agents.front().size(); ++k) {
        aux_add_agent(out, agents, histories, k, env, perturbation, initial);
    }
    // 5. the statistics
    return out;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

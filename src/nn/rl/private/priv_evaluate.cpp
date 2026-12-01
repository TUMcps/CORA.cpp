// priv_evaluate - the benchmark of an agent, the comparison of agents, the statistics over seeds
//
// See cora/nn/rl/evaluate.h. The set-based run is CORA's: the observation set plus the noise ball
// goes through the actor as a zonotope, the action set and the state set go into the reach of the
// control step. The attacked runs are at points, with the agent's actor and target critic.
//
// Syntax:
//           BenchmarkResult r = benchmark(agent, env, 0.05, EnvOptions::Initial::inf);
//
// See also: cora/nn/rl/evaluate.h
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

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/evaluate.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The return of the environment's episodes (the mean over its environments) under an attack on
/// the observations, or 0 without an attack.
double aux_attacked_return(const Agent &agent, CtrlEnvironment &env, const AttackActor &attack,
                           const Noise &noise, torch::Generator &generator) {
    const torch::TensorOptions options = agent.tensor_options();
    const NeuralNetwork actor = agent.actor().network();
    const NeuralNetwork critic = agent.critic(0).target_network();
    torch::NoGradGuard no_grad;
    torch::Tensor obs = env.reset().to(options);
    torch::Tensor active = torch::ones({env.num_envs()}, torch::kBool),
                  returns = torch::zeros({env.num_envs()}, torch::kFloat64);
    while (active.any().item<bool>()) {
        const torch::Tensor adversarial =
            attack_observation(attack, noise, obs, actor, critic, generator);
        const StepResult step = env.step(agent.act(adversarial).to(torch::kFloat64));
        returns += step.reward.to(torch::kCPU, torch::kFloat64) * active.to(torch::kFloat64);
        active = active & ~(step.terminated | step.truncated).to(torch::kCPU);
        obs = step.observation.to(options);
    }
    return returns.mean().item<double>();
}

/// The 0.95 quantile of Student's t distribution with df degrees of freedom (MATLAB's tinv(.95,
/// df)).
double aux_tinv95(int64_t df) {
    static const double table[] = {6.3138, 2.9200, 2.3534, 2.1318, 2.0150, 1.9432, 1.8946, 1.8595,
                                   1.8331, 1.8125, 1.7959, 1.7823, 1.7709, 1.7613, 1.7531, 1.7459,
                                   1.7396, 1.7341, 1.7291, 1.7247, 1.7207, 1.7171, 1.7139, 1.7109,
                                   1.7081, 1.7056, 1.7033, 1.7011, 1.6991, 1.6973};
    if (df < 1) return 0.0;
    if (df <= 30) return table[df - 1];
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
        for (const auto &row : rows) sum += row[j];
        const double mu = sum / double(seeds);
        for (const auto &row : rows) square += (row[j] - mu) * (row[j] - mu);
        // MATLAB's std (N - 1) and tinv(.95, seeds - 1)
        const double deviation = seeds > 1 ? std::sqrt(square / double(seeds - 1)) : 0.0;
        mean[j] = mu;
        conf[j] = aux_tinv95(int64_t(seeds) - 1) * deviation / std::sqrt(double(seeds));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The benchmark -----------------------------------------------------------------------------------

BenchmarkResult benchmark(const Agent &agent, CtrlEnvironment &env, double perturbation,
                          EnvOptions::Initial initial) {
    if (!(perturbation >= 0))
        CORA_FAIL(Error::out_of_domain, std::string("benchmark: the perturbation is not negative"));
    const int64_t n = env.observation_dim();
    const torch::Device device = torch_device(env.options().device);
    const BackendScope scope("torch:" + device.str());
    BenchmarkResult out;
    // NOLINTNEXTLINE(backend): the set-based run is in float64 on the environment's device
    const NeuralNetwork actor = agent.actor_network().to(DType::float64, device.str());
    const torch::TensorOptions options =
        torch::TensorOptions().dtype(torch::kFloat64).device(device);
    const Zonotope noise(from_torch(torch::zeros({n}, options)),
                         from_torch(perturbation * torch::eye(n, options)));
    // the actor's propagation as in training: lines over the neurons' bounds, errors as generators
    ZonotopeBatchOptions propagation;
    if (const auto *set_actor = std::get_if<SetActor>(&agent.options().actor.method)) {
        propagation.poly_method = set_actor->propagation.poly_method;
        propagation.approx_error_order = set_actor->propagation.approx_error_order;
    }
    Zonotope state = env.initial_set(initial);
    bool done = false;
    for (int64_t step = 1; !done; ++step) {
        const Zonotope in = state + noise;
        // the set of actions over the noise ball
        const ZonotopeBatch Y = actor.evaluate_zonotope_batch(
            from_torch(to_torch(in.center()).unsqueeze(0)),
            from_torch(to_torch(in.generators()).unsqueeze(0)), propagation);
        const Zonotope action(from_torch(to_torch(Y.c).squeeze(0)),
                              from_torch(to_torch(Y.G).squeeze(0)));
        SetStep s = env.step_set(state, action, step);
        out.reward += s.reward;
        out.failed = out.failed || s.failed;
        out.reach.time_interval.insert(out.reach.time_interval.end(), s.reach.time_interval.begin(),
                                       s.reach.time_interval.end());
        out.reach.time_point.insert(out.reach.time_point.end(), s.reach.time_point.begin(),
                                    s.reach.time_point.end());
        state = s.state;
        done = s.done;
    }
    // the attacked runs at points: the agent's attack options, else CORA's defaults
    AttackActor attack;
    if (const auto *own = std::get_if<AttackActor>(&agent.options().actor.method)) attack = *own;
    Noise ball;
    ball.radius = perturbation;
    torch::Generator generator =
        torch::make_generator<torch::CPUGeneratorImpl>(agent.options().seed + 2);
    const EnvOptions::Initial before = env.options().initial;
    env.set_initial(initial);
    attack.kind = AttackActor::Kind::naive;
    // the returns under the two attacks
    out.reward_adv_naive = aux_attacked_return(agent, env, attack, ball, generator);
    attack.kind = AttackActor::Kind::grad;
    out.reward_adv_grad = aux_attacked_return(agent, env, attack, ball, generator);
    env.set_initial(before);
    return out;
}

std::string agent_label(const Agent &agent) {
    const ActorMethod &actor = agent.options().actor.method;
    // the label names the method of the critic
    const bool set_critic = std::holds_alternative<SetCritic>(agent.options().critic.method);
    if (const auto *attack = std::get_if<AttackActor>(&actor)) {
        switch (attack->kind) {
        case AttackActor::Kind::rand:
            return "Random";
        case AttackActor::Kind::extreme:
            return "Extreme";
        case AttackActor::Kind::naive:
            return "Naive";
        case AttackActor::Kind::grad:
            return "Grad";
        }
        CORA_FAIL(Error::wrong_value, "agent_label: an unknown attack");
    }
    if (const auto *set = std::get_if<SetActor>(&actor)) {
        if (!set_critic) return "SA-PC";
        return set->omega == 0 ? "SA-SC-omega=0" : "SA-SC-omega=0.5";
    }
    return "PA-PC";
}

// The comparison ----------------------------------------------------------------------------------

Comparison compare_agents(const std::vector<const Agent *> &agents, CtrlEnvironment &env,
                          const std::vector<double> &perturbation, EnvOptions::Initial initial) {
    // every agent against every perturbation
    Comparison out;
    out.perturbation = perturbation;
    for (const Agent *agent : agents) {
        out.labels.push_back(agent_label(*agent));
        std::vector<double> reward, naive, grad;
        std::vector<bool> failed;
        for (const double epsilon : perturbation) {
            const BenchmarkResult r = benchmark(*agent, env, epsilon, initial);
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
    return out;
}

// The statistics ----------------------------------------------------------------------------------

Statistics evaluate_agents_statistically(const std::vector<std::vector<const Agent *>> &agents,
                                         const std::vector<std::vector<RlHistory>> &histories,
                                         CtrlEnvironment &env,
                                         const std::vector<double> &perturbation,
                                         EnvOptions::Initial initial) {
    if (!(!agents.empty() && agents.size() == histories.size()))
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("evaluate_agents_statistically: one history per agent"));
    Statistics out;
    out.perturbation = perturbation;
    const std::size_t seeds = agents.size(), count = agents.front().size();
    for (std::size_t k = 0; k < count; ++k) {
        out.labels.push_back(agent_label(*agents.front()[k]));
        // [seed][perturbation] of the three evaluations and [seed][episode] of the learning
        std::vector<std::vector<double>> reward, naive, grad, learn, q0;
        for (std::size_t s = 0; s < seeds; ++s) {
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
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

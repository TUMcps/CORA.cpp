// benchmark - the evaluations of an agent against a perturbation
//
// The set-based run (the state set plus the noise ball goes through the actor as a zonotope, the
// action set and the state set into the reach of the control step), and the returns at points
// under the naive and the gradient attack (the agent's attack options, else the defaults of
// AttackActor), with the agent's actor and target critic. Raises Error::out_of_domain if the
// perturbation is negative.
//
// Syntax:
//           BenchmarkResult r = benchmark(agent, env, perturbation);
//           BenchmarkResult r = benchmark(agent, env, perturbation, initial);
//
// Inputs:
//           agent - a trained agent
//           env - its CtrlEnvironment (with the set functions)
//           perturbation - the radius of the noise ball
//           initial - how the episodes start; optional
//
// Outputs:
//           r - the reachable set of the set-based run, its reward (a lower bound of the return),
//             whether its reachability analysis failed, and the returns under the two attacks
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
// CORA: nn/rl/agents/@agentRL/benchmark.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/sets/zonotope/zonotope.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

#include <cstdint>
#include <string>
#include <variant>

using namespace cora::sets;

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The attacked runs -------------------------------------------------------------------------------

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


// The steps ---------------------------------------------------------------------------------------

/// The backend of the environment's device.
std::string aux_backend(const CtrlEnvironment &env) {
    return "torch:" + torch_device(env.options().device).str();
}

/// The set-based run of the actor over the initial set with the observation noise: the reward, the
/// failure and the reach sets of the steps.
BenchmarkResult aux_set_run(const Agent &agent, CtrlEnvironment &env, double perturbation,
                            EnvOptions::Initial initial) {
    const int64_t n = env.observation_dim();
    const torch::Device device = torch_device(env.options().device);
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
    return out;
}

/// The runs at points under the naive and the gradient attack on the observations, the agent's
/// attack options, else the defaults of AttackActor; the returns go to the result.
void aux_attacked_runs(const Agent &agent, CtrlEnvironment &env, double perturbation,
                       EnvOptions::Initial initial, BenchmarkResult &out) {
    AttackActor attack;
    if (const auto *own = std::get_if<AttackActor>(&agent.options().actor.method)) {
        attack = *own;
    }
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
}

/// Raises if the perturbation is negative.
void aux_check_perturbation(double perturbation) {
    if (!(perturbation >= 0)) {
        CORA_FAIL(Error::out_of_domain, std::string("benchmark: the perturbation is not negative"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

BenchmarkResult benchmark(const Agent &agent, CtrlEnvironment &env, double perturbation,
                          EnvOptions::Initial initial) {
    // check inputs
    InputChecks checks;

    // 1. fail for a negative perturbation
    aux_check_perturbation(perturbation);
    // 2. the backend of the environment's device
    const BackendScope scope(aux_backend(env));
    // 3. the set-based run over the initial set
    BenchmarkResult out = aux_set_run(agent, env, perturbation, initial);
    // 4. the attacked runs at points
    aux_attacked_runs(agent, env, perturbation, initial, out);
    // 5. the reward under the set-based run and the attacks
    return out;
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //

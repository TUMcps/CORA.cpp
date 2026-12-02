// benchmark - the evaluations of an agent against a perturbation
//
// CORA's benchmark: the set-based run (the state set plus the noise ball goes through the actor
// as a zonotope, the action set and the state set into the reach of the control step), and the
// returns at points under the naive and the gradient attack (the agent's attack options, else
// CORA's defaults), with the agent's actor and target critic.
//
// Syntax:
//           BenchmarkResult r = benchmark(agent, env, perturbation);
//           BenchmarkResult r = benchmark(agent, env, perturbation, initial);
//
// Inputs:
//           agent - a trained agent
//           env - its CtrlEnvironment (with the set functions)
//           perturbation - the radius of the noise ball
//           initial - how the episodes start
//
// Outputs:
//           r - the reachable set and the three returns
//
// See also: compare_agents, cora/nn/rl/evaluate.h
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/agents/@agentRL/benchmark.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/evaluate.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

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

} // namespace


// ===========================================  MAIN  =========================================== //

BenchmarkResult benchmark(const Agent &agent, CtrlEnvironment &env, double perturbation,
                          EnvOptions::Initial initial) {
    // check inputs
    InputChecks checks;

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

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

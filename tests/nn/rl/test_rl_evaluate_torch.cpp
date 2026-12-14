// test_rl_evaluate_torch - the benchmark of an agent, the comparison of agents, the statistics
//
// run up to the linearization error of the reach, and so are the returns under both attacks; a
// larger perturbation never raises the lower bound of the return; the labels name the agents'
// methods as CORA's plots do; the comparison runs every agent and perturbation; the statistics are
// the mean over the seeds and the half-width tinv(.95, seeds - 1) std / sqrt(seeds) of CORA's
// evaluation.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// PROPERTY: at the perturbation 0 the set-based return of the benchmark is that of the agent's own
// PROPERTY: nn/rl/agents/@agentRL/benchmark.m
// CORA: nn/rl/agents/@agentRL/benchmark.m
// CORA: nn/rl/functions/compareAgents.m
// CORA: nn/rl/functions/evaluateAgentsStatistically.m
// CORA: nn/rl/@ctrlEnvironment/step.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "rl_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::nn;
using namespace cora::nn::rl;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's Quadrocopter 1D: x1' = x2, x2' = (u + 1) / (2 m) - g.
NonlinearSys aux_plant() {
    const double m = 0.05, g = 9.81;
    return NonlinearSys(
        [=](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], (u[0] + 1.0) / (2 * m) - g};
        },
        2, 1);
}

/// The benchmark's environment with CORA's rewards (-|x1| - 0.01 |x2| at the end, the worst case of
/// that over a reachable set) and collision.
CtrlEnvironment aux_env(const std::string &device) {
    EnvOptions o;
    o.x0_inf = {-4.0, 0.0};
    o.x0_sup = {4.0, 0.0};
    o.dt = 0.1, o.time_step = 0.05, o.max_step = 0.05, o.max_steps = 3, o.device = device;
    o.reach.time_step = 0.05;
    CtrlEnvironment env(
        aux_plant(),
        [](const torch::Tensor &x, const torch::Tensor &) {
            return -(x.select(1, x.size(1) - 1).abs() * torch::tensor({1.0, 0.01}, x.options()))
                        .sum(1);
        },
        [](const torch::Tensor &x) { return (x.slice(2, 0, 2).abs() < 0.05).all(2).all(1); }, o);
    env.set_set_functions(
        [](const ReachSet<> &R) {
            // CORA's worst case of w x over the last set, w = (1, 0.01, 0), on the sets' device
            const torch::TensorOptions on = to_torch(R.time_point.back().center()).options();
            const Tensor w = from_torch(torch::tensor({1.0, 0.01, 0.0}, on));
            const Tensor w_neg = from_torch(torch::tensor({-1.0, -0.01, 0.0}, on));
            const double upper = R.time_point.back().support_function(w).item();
            const double lower = -R.time_point.back().support_function(w_neg).item();
            return -std::max(std::abs(lower), std::abs(upper));
        },
        [](const ReachSet<> &R) {
            // CORA's norm of the center of the first set
            return to_torch(R.time_point.front().center()).norm().item<double>() < 0.05;
        });
    return env;
}

NeuralNetwork aux_actor(const std::string &device, uint64_t seed) {
    return rl_test::random_network({2, 8, 1}, {ReLU(), Tanh()}, seed,
                                   torch::TensorOptions().dtype(torch::kFloat32).device(device));
}

NeuralNetwork aux_critic(const std::string &device) {
    return rl_test::random_network({3, 8, 1}, {ReLU()}, 5,
                                   torch::TensorOptions().dtype(torch::kFloat32).device(device));
}

/// The return of the agent's own actions from the initial state `inf`.
double aux_own_return(const Agent &agent, CtrlEnvironment &env) {
    env.set_initial(EnvOptions::Initial::inf);
    torch::Tensor obs = env.reset().to(agent.tensor_options());
    double total = 0.0;
    for (bool done = false; !done;) {
        const StepResult r = env.step(agent.act(obs).to(torch::kFloat64));
        total += r.reward.item<double>();
        done = r.terminated.item<bool>();
        obs = r.observation.to(agent.tensor_options());
    }
    return total;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    // the random inputs come from a fixed seed
    torch::manual_seed(4);
    for (const std::string &device : rl_test::devices()) {
        CtrlEnvironment env = aux_env(device);
        DdpgOptions o;
        o.noise.radius = 0.1;
        o.device = device;
        DdpgAgent point(aux_actor(device, 2), aux_critic(device), o);
        o.actor.method = SetActor{};
        o.critic.method = SetCritic{};
        DdpgAgent set(aux_actor(device, 2), aux_critic(device), o);
        // no perturbation: the set-based return and the attacked returns are the run's own
        const double own = aux_own_return(point, env);
        const BenchmarkResult zero = benchmark(point, env, 0.0);
        check(std::abs(zero.reward - own) < 0.05 * (1 + std::abs(own)),
              "at the perturbation 0 the lower bound of the return is the run's, " +
                  std::to_string(zero.reward) + " vs " + std::to_string(own));
        check(std::abs(zero.reward_adv_naive - own) < 1e-9 &&
                  std::abs(zero.reward_adv_grad - own) < 1e-9,
              "without a perturbation an attack changes nothing");
        check(!zero.reach.time_point.empty(), "the benchmark returns the reachable set");
        // a larger perturbation lowers the lower bound, the attacks lower the return
        env.set_initial(EnvOptions::Initial::symmetric);
        const BenchmarkResult big = benchmark(point, env, 0.5);
        check(big.reward <= zero.reward + 1e-6,
              "a larger perturbation does not raise the lower bound");
        check(big.reward_adv_naive <= own + 1e-6 && big.reward_adv_grad <= own + 1e-6,
              "the attacks lower the return or leave it");
        check(env.options().initial == EnvOptions::Initial::symmetric,
              "the benchmark restores the environment's initial states");
        // labels, comparison, statistics
        check(agent_label(point) == "PA-PC" && agent_label(set) == "SA-SC-omega=0.5",
              "the labels of the plots");
        DdpgOptions attack = o;
        attack.actor.method = AttackActor{};
        attack.critic.method = PointCritic{};
        std::string labels;
        for (const auto kind : {AttackActor::Kind::rand, AttackActor::Kind::extreme,
                                AttackActor::Kind::naive, AttackActor::Kind::grad}) {
            AttackActor a;
            // the attacks in turn
            a.kind = kind;
            attack.actor.method = a;
            labels +=
                agent_label(DdpgAgent(aux_actor(device, 2), aux_critic(device), attack)) + " ";
        }
        attack.actor.method = SetActor{0.1, 0.0, {}};
        const std::string omega0 =
            agent_label(DdpgAgent(aux_actor(device, 2), aux_critic(device), attack));
        o.actor.method = SetActor{0.1, 0.0, {}};
        // the labels of the baselines and of the weights
        check(labels == "Random Extreme Naive Grad " && omega0 == "SA-PC" &&
                  agent_label(DdpgAgent(aux_actor(device, 2), aux_critic(device), o)) ==
                      "SA-SC-omega=0",
              "the labels of the baselines and of the weights");
        const Comparison c = compare_agents({&point, &set}, env, {0.0, 0.05});
        check(c.labels.size() == 2 && c.reward.size() == 2 && c.reward[1].size() == 2 &&
                  std::abs(c.reward[0][0] - zero.reward) < 1e-9,
              "the comparison runs every agent and perturbation");
        check(c.failed.size() == 2 && !c.failed[0][0] && !c.failed[1][1] && !zero.failed,
              "a reach that succeeds is not flagged as failed");
        DdpgAgent point2(aux_actor(device, 7), aux_critic(device), DdpgOptions{});
        RlHistory h1, h2;
        h1.reward = {-4.0, -2.0}, h1.q0 = {1.0, 2.0};
        h2.reward = {-6.0, -4.0}, h2.q0 = {3.0, 4.0};
        const Statistics s =
            evaluate_agents_statistically({{&point}, {&point2}}, {{h1}, {h2}}, env, {0.0});
        // the statistics are the mean and CORA's confidence interval over the seeds
        const double a = benchmark(point, env, 0.0).reward, b = benchmark(point2, env, 0.0).reward;
        const double deviation = std::abs(a - b) / std::sqrt(2.0);
        check(std::abs(s.mean_reward[0][0] - 0.5 * (a + b)) < 1e-9 &&
                  std::abs(s.conf_reward[0][0] - 6.3138 * deviation / std::sqrt(2.0)) < 1e-6,
              "the statistics are the mean and CORA's confidence interval over the seeds");
        check(std::abs(s.mean_learn_reward[0][0] + 5.0) < 1e-12 &&
                  std::abs(s.mean_learn_q0[0][1] - 3.0) < 1e-12,
              "the learning curves are the means");
        // the functions of the sets are needed
        EnvOptions plain;
        plain.x0_inf = {0.0, 0.0};
        plain.x0_sup = {0.0, 0.0};
        CtrlEnvironment bare(
            aux_plant(),
            [](const torch::Tensor &x, const torch::Tensor &) {
                return x.select(2, 0).select(1, 0);
            },
            [](const torch::Tensor &x) { return x.select(2, 0).select(1, 0) > 1; }, plain);
        check(test::raises([&] { benchmark(point, bare, 0.0); }, Error::wrong_value),
              "the benchmark needs the functions of the sets");
        check(test::raises([&] { benchmark(point, env, -1.0); }, Error::out_of_domain),
              "the perturbation is not negative");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

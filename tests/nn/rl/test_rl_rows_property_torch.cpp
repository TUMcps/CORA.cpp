// test_rl_rows_property_torch - the parts of reinforcement learning on random data
//
// The buffer returns the rows that were stored, also after it wrapped, the environment starts in
// its initial set and steps by its plant, actor and critic are their networks and their gradients
// are those of finite differences, the targets of an agent are CORA's formulas, the comparisons
// hold the benchmark of each agent and perturbation, and a step of an optimizer goes against the
// gradient and lowers a quadratic.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl, Lukas Koller, Tobias Ladner
// CORA: nn/rl/@buffer/buffer.m
// CORA: nn/rl/@buffer/fillBuffer.m
// CORA: nn/rl/@buffer/storeVisualData.m
// CORA: nn/rl/@ctrlEnvironment/ctrlEnvironment.m
// CORA: nn/rl/@ctrlEnvironment/reset.m
// CORA: nn/rl/@actor/actor.m
// CORA: nn/rl/@critic/critic.m
// CORA: nn/rl/agents/@agentRL/agentRL.m
// CORA: nn/rl/agents/agentDDPG.m
// CORA: nn/rl/agents/agentTD3.m
// CORA: nn/rl/functions/compareAgents.m
// CORA: nn/rl/functions/evaluateAgentsStatistically.m
// CORA: nn/optim/nnOptimizer.m:nnOptimizer
// CORA: nn/optim/nnOptimizer.m:deleteGrad
// CORA: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer
// CORA: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer
// PROPERTY: nn/rl/@buffer/buffer.m
// PROPERTY: nn/rl/@buffer/fillBuffer.m
// PROPERTY: nn/rl/@buffer/storeVisualData.m
// PROPERTY: nn/rl/@ctrlEnvironment/ctrlEnvironment.m
// PROPERTY: nn/rl/@ctrlEnvironment/reset.m
// PROPERTY: nn/rl/@actor/actor.m
// PROPERTY: nn/rl/@critic/critic.m
// PROPERTY: nn/rl/agents/@agentRL/agentRL.m
// PROPERTY: nn/rl/agents/agentDDPG.m
// PROPERTY: nn/rl/agents/agentTD3.m
// PROPERTY: nn/rl/functions/compareAgents.m
// PROPERTY: nn/rl/functions/evaluateAgentsStatistically.m
// PROPERTY: nn/optim/nnOptimizer.m:nnOptimizer
// PROPERTY: nn/optim/nnOptimizer.m:deleteGrad
// PROPERTY: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer
// PROPERTY: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/rl/replay_buffer.h"
#include "cora/nn/train/optimizer.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/sets/zonotope/zonotope.h"
#include "rl_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

double gap(const torch::Tensor &a, const torch::Tensor &b) {
    return a.sizes() == b.sizes() ? (a - b).abs().max().item<double>() : 1e300;
}

/// Rows are stored as a ring: after any additions the buffer holds the last `capacity` of them.
void buffers_return_what_was_stored() {
    torch::manual_seed(141);
    const auto o = rl_test::cpu64();
    for (int t = 0; t < 6; ++t) {
        const int64_t capacity = 5 + t, n = 1 + t % 3, m = 1 + t % 2;
        ReplayBuffer buffer(capacity, n, m, 0, o, 3 + t);
        std::vector<torch::Tensor> states, actions;
        int64_t added = 0;
        for (int round = 0; round < 3; ++round) {
            const int64_t N = 2 + (t + round) % 4;
            const torch::Tensor s = torch::rand({N, n}, o), a = torch::rand({N, m}, o);
            // the reward numbers the row
            const torch::Tensor r = torch::arange(added, added + N, o);
            buffer.add({s, a, r, s + 1.0, torch::remainder(r, 2.0)});
            states.push_back(s);
            actions.push_back(a);
            added += N;
            check(buffer.size() == std::min(added, capacity) &&
                      buffer.position() == added % capacity,
                  "fillBuffer: the size and the position of the ring");
        }
        const torch::Tensor S = torch::cat(states, 0), A = torch::cat(actions, 0);
        const Batch b = buffer.sample(64);
        bool stored = true;
        for (int64_t k = 0; k < 64; ++k) {
            const auto i = int64_t(b.reward[k].item<double>());
            stored = stored && i >= added - buffer.size() && i < added &&
                     gap(b.state[k], S[i]) == 0 && gap(b.action[k], A[i]) == 0 &&
                     gap(b.next_state[k], S[i] + 1.0) == 0 &&
                     b.terminated[k].item<double>() == double(i % 2);
        }
        check(stored, "buffer: a sample holds stored rows");
        // trajectories of an episode are appended
        const torch::Tensor x = torch::rand({2, 2}, o), y = torch::rand({3, 2}, o),
                            z = torch::rand({1, 2}, o);
        buffer.store_visual(x, t);
        buffer.store_visual(y, t);
        buffer.store_visual(z, t + 2);
        check(buffer.visual_episodes() == std::vector<int64_t>({t, t + 2}) &&
                  gap(buffer.visual_data()[0], torch::cat({x, y}, 0)) == 0 &&
                  gap(buffer.visual_data()[1], z) == 0,
              "storeVisualData: the trajectories per episode");
    }
}

/// An environment of x' = u starts in its initial set and steps by x + dt u.
void environments_start_and_step() {
    torch::manual_seed(142);
    const auto o = rl_test::cpu64();
    for (int t = 0; t < 4; ++t) {
        using cora::tensor::Expr;
        const int64_t n = 1 + t % 2, envs = 1 + t;
        EnvOptions options;
        for (int64_t i = 0; i < n; ++i) {
            options.x0_inf.push_back(-1.0 - double(i + t));
            options.x0_sup.push_back(0.5 + double(i));
        }
        options.dt = 0.1 * (t + 1), options.time_step = options.dt, options.max_step = options.dt;
        options.num_envs = envs, options.collision_check = false, options.seed = 5 + t;
        // the plant x' = u with a reward of the state
        CtrlEnvironment env(
            dynamics::NonlinearSys(
                [](const std::vector<Expr> &, const std::vector<Expr> &u) { return u; }, n, n),
            [](const torch::Tensor &x, const torch::Tensor &) {
                return x.select(1, x.size(1) - 1).sum(1) * 2.0;
            },
            [](const torch::Tensor &x) { return x.slice(2, 0, 1).gt(1e9).any(2).any(1); }, options);
        check(env.observation_dim() == n && env.action_dim() == n && env.num_envs() == envs,
              "ctrlEnvironment: its dimensions");
        const torch::Tensor lo = torch::tensor(options.x0_inf, o),
                            hi = torch::tensor(options.x0_sup, o);
        // the environments start inside the initial set
        const torch::Tensor x = env.reset();
        check(x.size(0) == envs && x.size(1) == n && x.ge(lo).all().item<bool>() &&
                  x.le(hi).all().item<bool>() && env.step_number() == 1,
              "reset: states of the initial set");
        const torch::Tensor u = torch::rand({envs, n}, o) - 0.5;
        const StepResult r = env.step(u);
        check(gap(r.observation, x + options.dt * u) < 1e-9, "ctrlEnvironment: x + dt u");
        check(gap(r.reward, 2.0 * r.observation.sum(1)) < 1e-9, "ctrlEnvironment: the reward");
        env.set_initial(EnvOptions::Initial::sup);
        check(gap(env.reset(), hi.expand({envs, n})) == 0, "reset: the upper bound");
        const sets::Zonotope box = env.initial_set(EnvOptions::Initial::uniform);
        check(gap(to_torch(box.center()), 0.5 * (lo + hi)) < 1e-12 &&
                  gap(to_torch(box.generators()), torch::diag(0.5 * (hi - lo))) < 1e-12,
              "ctrlEnvironment: the initial set");
    }
}

/// Actor and critic evaluate their networks; the targets start as copies; the gradient of the
/// critic is that of finite differences; the targets of the agents are CORA's.
void agents_are_their_networks_and_formulas() {
    for (int t = 0; t < 4; ++t) {
        torch::manual_seed(143 + t);
        const int64_t n = 1 + t % 3, m = 1 + t % 2;
        const auto o = rl_test::cpu64();
        DdpgOptions options = rl_test::small_options();
        options.gamma = 0.5 + 0.1 * t;
        const NeuralNetwork actor = rl_test::small_actor(n, m, 10 + t),
                            critic = rl_test::small_critic(n + m, 20 + t),
                            second = rl_test::small_critic(n + m, 30 + t);
        DdpgAgent ddpg(actor, critic, options);
        Td3Options three;
        static_cast<AgentOptions &>(three) = options;
        three.target_noise = 0.0;
        Td3Agent td3(actor, critic, second, three);
        // random states and actions
        const torch::Tensor s = torch::rand({5, n}, o), a = torch::rand({5, m}, o);
        const auto forward = [](const NeuralNetwork &net, const torch::Tensor &x) {
            return to_torch(net.evaluate(from_torch(x)));
        };
        check(gap(ddpg.actor().act(s), forward(actor, s)) < 1e-12 &&
                  gap(ddpg.actor().act_target(s), forward(actor, s)) < 1e-12,
              "actor: the network and its copy");
        const torch::Tensor q = forward(critic, torch::cat({s, a}, 1));
        check(gap(ddpg.critic().value(s, a), q) < 1e-12 &&
                  gap(ddpg.critic().value_target(s, a), q) < 1e-12,
              "critic: the network of state and action");
        // d sum Q / d a against central differences
        torch::Tensor v = a.clone().set_requires_grad(true);
        // value() records no gradient: through the module that the training differentiates
        ddpg.critic().module()->forward(torch::cat({s, v}, 1)).sum().backward();
        const torch::Tensor h = 1e-6 * torch::rand_like(a);
        const double difference =
            (ddpg.critic().value(s, a + h).sum() - ddpg.critic().value(s, a - h).sum())
                .item<double>() /
            2;
        check(std::abs(difference - (v.grad() * h).sum().item<double>()) < 1e-10,
              "critic: the gradient");
        // the targets r + (1 - done) gamma Q'(s', pi'(s')), of TD3 the smaller critic
        const torch::Tensor r = torch::rand({5}, o), d = torch::arange(5, o).remainder(2);
        const Batch batch{s, a, r, torch::rand({5, n}, o), d};
        const torch::Tensor next =
            torch::cat({batch.next_state, forward(actor, batch.next_state)}, 1);
        const torch::Tensor q1 = forward(critic, next), q2 = forward(second, next);
        const torch::Tensor keep = ((1 - d) * options.gamma).unsqueeze(1);
        check(gap(ddpg.target_values(batch), r.unsqueeze(1) + keep * q1) < 1e-10,
              "agentDDPG: the targets");
        check(gap(td3.target_values(batch), r.unsqueeze(1) + keep * torch::min(q1, q2)) < 1e-10,
              "agentTD3: the targets of the smaller critic");
        check(ddpg.num_critics() == 1 && td3.num_critics() == 2 && !ddpg.ready(),
              "agentRL: its critics, and an empty buffer");
        ddpg.observe(s, a, r, batch.next_state, d);
        check(ddpg.buffer().size() == 5 && ddpg.ready(), "agentRL: what it observes is stored");
    }
}

/// compare_agents holds the benchmark of each agent and perturbation; the statistics of seeds are
/// their means.
void comparisons_hold_the_benchmarks() {
    torch::manual_seed(144);
    DdpgAgent a(rl_test::small_actor(2, 1, 41), rl_test::small_critic(3, 42),
                rl_test::small_options()),
        b(rl_test::small_actor(2, 1, 43), rl_test::small_critic(3, 44), rl_test::small_options());
    CtrlEnvironment env = rl_test::quad_env();
    const std::vector<double> eps{0.0, 0.1};
    const Comparison c = compare_agents({&a, &b}, env, eps);
    check(c.labels.size() == 2 && c.perturbation == eps && c.reward.size() == 2,
          "compareAgents: an entry per agent");
    for (std::size_t p = 0; p < 2; ++p) {
        const double ra = benchmark(a, env, eps[p]).reward, rb = benchmark(b, env, eps[p]).reward;
        check(c.reward[0][p] == ra && c.reward[1][p] == rb && ra != rb,
              "compareAgents: the benchmark of the agent");
    }
    // one method with two seeds
    RlHistory h;
    h.reward = {1.0, 2.0};
    h.q0 = {0.5, 0.5};
    const Statistics s = evaluate_agents_statistically({{&a}, {&b}}, {{h}, {h}}, env, eps);
    for (std::size_t p = 0; p < 2; ++p) {
        check(std::abs(s.mean_reward[0][p] - 0.5 * (c.reward[0][p] + c.reward[1][p])) < 1e-12,
              "evaluateAgentsStatistically: the mean over the seeds");
    }
}

/// A step of SGD is w - lr g, Adam's first step lr against the sign of g; both lower a random
/// quadratic; zero_grad clears the gradient; values out of range are refused.
void optimizers_lower_a_quadratic() {
    const auto o = rl_test::cpu64();
    for (int t = 0; t < 8; ++t) {
        torch::manual_seed(145 + t);
        const torch::Tensor M = torch::randn({3, 3}, o), A = M.t().matmul(M) + torch::eye(3, o),
                            b = torch::randn({3}, o), w0 = torch::randn({3}, o);
        const auto value = [&](const torch::Tensor &w) {
            return (0.5 * w.dot(A.matmul(w)) - b.dot(w)).item<double>();
        };
        const torch::Tensor g = A.matmul(w0) - b;
        const double lr = 0.5 / A.norm().item<double>();
        for (const bool adam : {false, true}) {
            torch::Tensor w = w0.clone().set_requires_grad(true);
            const double rate = adam ? 1e-4 : lr;
            // one step from the same start
            const auto optimizer = make_optimizer({w}, adam ? OptimizerOptions::adam(rate)
                                                            : OptimizerOptions::sgd(rate, 0.0));
            w.mutable_grad() = g.clone();
            optimizer->step();
            const torch::Tensor want = adam ? w0 - rate * g.sign() : w0 - rate * g;
            check(gap(w.detach(), want) < (adam ? 1e-7 : 1e-12),
                  adam ? "nnAdamOptimizer: the first step" : "nnSGDOptimizer: w - lr g");
            check(value(w.detach()) < value(w0), "nnOptimizer: the step lowers the quadratic");
            optimizer->zero_grad();
            check(!w.grad().defined() || w.grad().abs().sum().item<double>() == 0,
                  "deleteGrad: no gradient");
        }
    }
    check(test::raises([] { OptimizerOptions::sgd(-0.1, 0.0).validate(); }, Error::wrong_value),
          "nnOptimizer: a negative learning rate");
    check(test::raises([] { OptimizerOptions::adam(0.1, 1.5).validate(); }, Error::wrong_value),
          "nnAdamOptimizer: beta1 above 1");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    buffers_return_what_was_stored();
    environments_start_and_step();
    agents_are_their_networks_and_formulas();
    comparisons_hold_the_benchmarks();
    optimizers_lower_a_quadratic();
    return test::finish("rl rows property (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

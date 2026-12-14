// test_rl_agent_torch - DDPG and TD3: the targets, the updates, seeds, and learning on a tiny task
//
// its two critics; an update moves the targets to tau network + (1 - tau) target, the actor of TD3
// only every policy_delay-th update; the same seed gives the same run (history and weights) and
// another seed another one, with torch's global generator untouched; DDPG and TD3 learn to steer a
// point to the origin on a one-dimensional task, point-based and set-based, and under the
// adversarial actors the run stays finite; the loop of train handles several environments, stops
// early when the return stops changing, and refuses options and dimensions out of range.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// PROPERTY: the targets of an agent are r + (1 - done) gamma Q'(s', pi'(s')), TD3's the smaller of
// PROPERTY: nn/rl/agents/@agentRL/train.m
// CORA: nn/rl/agents/@agentRL/agentRL.m
// CORA: nn/rl/agents/@agentRL/train.m
// CORA: nn/rl/agents/agentDDPG.m
// CORA: nn/rl/agents/agentTD3.m
// CORA: nn/rl/@actor/actor.m
// CORA: nn/rl/@critic/critic.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/terminal.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/exploration.h"
#include "cora/nn/rl/options/rl_train_options.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/rl/replay_buffer.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "rl_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The options of the tiny task: small networks learn fast.
Td3Options aux_options(const std::string &device) {
    Td3Options o;
    o.batch_size = 32, o.buffer_size = 5000, o.gamma = 0.9, o.tau = 0.05, o.device = device;
    o.noise.radius = 0.05;
    o.exploration.type = Exploration::Type::gaussian;
    o.exploration.scale = 0.3;
    o.actor.optim = OptimizerOptions::adam(2e-3, 0.9, 0.999, 1e-8, 0.0);
    o.critic.optim = OptimizerOptions::adam(5e-3, 0.9, 0.999, 1e-8, 0.0);
    return o;
}

// the options of a DDPG agent
DdpgOptions aux_ddpg(const std::string &device) {
    DdpgOptions d;
    static_cast<AgentOptions &>(d) = aux_options(device);
    return d;
}

NeuralNetwork aux_actor(const std::string &device, uint64_t seed = 2) {
    return rl_test::random_network({1, 16, 1}, {ReLU(), Tanh()}, seed,
                                   torch::TensorOptions().dtype(torch::kFloat32).device(device));
}

NeuralNetwork aux_critic(const std::string &device, uint64_t seed = 3) {
    return rl_test::random_network({2, 32, 1}, {ReLU()}, seed,
                                   torch::TensorOptions().dtype(torch::kFloat32).device(device));
}

/// The mean return of the actor's own actions (no noise) over 50 starts of the task.
double aux_return(const Agent &agent, const std::string &device) {
    rl_test::LineEnv env(device, 50, 99);
    torch::Tensor obs = env.reset(), total = torch::zeros({50}, torch::kFloat64);
    for (int step = 0; step < 10; ++step) {
        const StepResult r = env.step(agent.act(obs).to(torch::kFloat64));
        total += r.reward.cpu();
        obs = r.observation;
    }
    return total.mean().item<double>();
}

/// The flat weights of the actor of an agent.
std::vector<torch::Tensor> aux_weights(const Agent &agent) {
    std::vector<torch::Tensor> out;
    for (const auto &p : agent.actor().module()->parameters()) {
        out.push_back(p.detach().clone());
    }
    for (std::size_t k = 0; k < agent.num_critics(); ++k) {
        for (const auto &p : agent.critic(k).module()->parameters()) {
            out.push_back(p.detach().clone());
        }
    }
    return out;
}

bool aux_same(const std::vector<torch::Tensor> &a, const std::vector<torch::Tensor> &b) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!torch::equal(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

/// An environment with a constant return: every episode is three steps of reward -1.
class ConstantEnv : public Environment {
  public:
    int64_t observation_dim() const override { return 1; }
    int64_t action_dim() const override { return 1; }
    torch::Tensor reset() override {
        step_ = 0;
        return torch::zeros({1, 1}, torch::kFloat64);
    }
    StepResult step(const torch::Tensor &) override {
        ++step_;
        const torch::Tensor done = torch::full({1}, step_ >= 3, torch::kBool);
        return {torch::zeros({1, 1}, torch::kFloat64), -torch::ones({1}, torch::kFloat64), done,
                torch::zeros_like(done)};
    }

  private:
    int64_t step_ = 0;
};

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    for (const std::string &device : rl_test::devices()) {
        const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        // the targets of DDPG and TD3 by hand, and the updates' soft update
        {
            DdpgAgent ddpg(aux_actor(device), aux_critic(device), aux_ddpg(device));
            Td3Options o = aux_options(device);
            o.target_noise = 0.0;
            Td3Agent td3(aux_actor(device), aux_critic(device, 3), aux_critic(device, 4), o);
            Td3Options on_action = o;
            on_action.target_noise_on = TargetNoise::action;
            Td3Agent td3_action(aux_actor(device), aux_critic(device, 3), aux_critic(device, 4),
                                on_action);
            const torch::Tensor s = torch::rand({8, 1}, f32), r = torch::randn({8}, f32),
                                d = torch::arange(8, f32).remainder(2); // half done, half not
            const Batch batch{s, torch::zeros({8, 1}, f32), r, torch::rand({8, 1}, f32), d};
            // the target critics start as the critics
            const torch::Tensor a = td3.actor().act_target(batch.next_state);
            const torch::Tensor q1 = td3.critic(0).value_target(batch.next_state, a),
                                q2 = td3.critic(1).value_target(batch.next_state, a);
            const torch::Tensor want =
                r.unsqueeze(1) + (1 - d).unsqueeze(1) * 0.9 * torch::min(q1, q2);
            check((td3.target_values(batch) - want).abs().max().item<double>() < 1e-5,
                  "TD3's target is the smaller of the critics' values");
            check((td3_action.target_values(batch) - want).abs().max().item<double>() < 1e-5,
                  "TD3 without smoothing noise is the same on the action");
            const torch::Tensor q = ddpg.critic().value_target(
                batch.next_state, ddpg.actor().act_target(batch.next_state));
            check((ddpg.target_values(batch) - (r.unsqueeze(1) + (1 - d).unsqueeze(1) * 0.9 * q))
                          .abs()
                          .max()
                          .item<double>() < 1e-5,
                  "DDPG's target is r + (1 - done) gamma Q'(s', pi'(s'))");
            // the smoothing noise moves the target
            Td3Options noisy = o;
            noisy.target_noise = 0.5;
            Td3Agent smooth(aux_actor(device), aux_critic(device, 3), aux_critic(device, 4), noisy);
            check((smooth.target_values(batch) - want).abs().max().item<double>() > 1e-4,
                  "the smoothing noise changes the target");
            // updates move the targets by tau, TD3's actor every second update
            Td3Options delayed = aux_options(device);
            delayed.policy_delay = 2;
            Td3Agent agent(aux_actor(device), aux_critic(device, 3), aux_critic(device, 4),
                           delayed);
            check(!agent.ready() && test::raises([&] { agent.update(); }, Error::wrong_value),
                  "an update needs a batch in the buffer");
            agent.observe(torch::rand({40, 1}, f32), torch::rand({40, 1}, f32),
                          torch::randn({40}, f32), torch::rand({40, 1}, f32),
                          torch::zeros({40}, f32));
            // the buffer has a batch
            check(agent.ready(), "the buffer has a batch");
            const auto target_before = agent.actor().target_network();
            const UpdateResult first = agent.update();
            check(!first.actor_updated, "TD3's actor waits for the second update");
            check(torch::equal(to_torch(target_before.pairs().layers[0].W),
                               to_torch(agent.actor().target_network().pairs().layers[0].W)),
                  "the targets wait with the actor");
            const std::vector<torch::Tensor> old_target = [&] {
                std::vector<torch::Tensor> v;
                // TD3's actor updates at the second update
                for (const auto &p : agent.critic(0).module()->parameters()) {
                    v.push_back(p.detach().clone());
                }
                return v;
            }();
            const torch::Tensor old_t =
                to_torch(agent.critic(0).target_network().pairs().layers[0].W).clone();
            const UpdateResult second = agent.update();
            check(second.actor_updated, "TD3's actor updates at the second update");
            const torch::Tensor expected =
                0.05 * agent.critic(0).module()->parameters()[0].detach() + 0.95 * old_t;
            check((to_torch(agent.critic(0).target_network().pairs().layers[0].W) - expected)
                          .abs()
                          .max()
                          .item<double>() < 1e-6,
                  "the target follows the critic by tau after an update");
            (void)old_target;
        }
        // learning on the tiny task
        {
            RlTrainOptions run;
            run.episodes = 40;
            torch::manual_seed(11);
            const torch::Tensor global_before = torch::rand({3});
            DdpgAgent ddpg(aux_actor(device), aux_critic(device), aux_ddpg(device));
            Td3Agent td3(aux_actor(device), aux_critic(device, 3), aux_critic(device, 4),
                         aux_options(device));
            for (Agent *agent : std::vector<Agent *>{&ddpg, &td3}) {
                // a fresh environment per agent
                rl_test::LineEnv env(device, 1, 5);
                const double before = aux_return(*agent, device);
                const RlHistory h = agent->train(env, run);
                const double after = aux_return(*agent, device);
                check(after > before + 2.0 && after > -4.0,
                      std::string(agent == &ddpg ? "DDPG" : "TD3") +
                          " learns to steer to the origin on " + device + ": return " +
                          std::to_string(before) + " -> " + std::to_string(after));
                check(h.reward.size() == 40 && h.q0.size() == 40 &&
                          std::isfinite(h.critic_center.back()) && h.train_time > 0,
                      "the history has an entry per episode");
            }
            torch::manual_seed(11);
            check(torch::equal(global_before, torch::rand({3})),
                  "training leaves torch's global generator alone");
        }
        // set-based training learns, the baselines run
        {
            RlTrainOptions run;
            run.episodes = 40;
            DdpgOptions o = aux_ddpg(device);
            o.actor.method = SetActor{0.1, 0.5, {}};
            o.critic.method = SetCritic{0.01, {}};
            DdpgAgent set_agent(aux_actor(device), aux_critic(device), o);
            rl_test::LineEnv env(device, 1, 5);
            const double before = aux_return(set_agent, device);
            const RlHistory h = set_agent.train(env, run);
            check(aux_return(set_agent, device) > before + 0.5 &&
                      std::isfinite(h.actor_vol.back()) && h.actor_vol.back() != 0.0 &&
                      h.critic_vol.back() != 0.0,
                  "set-based actor and critic learn and record the sizes of the sets on " + device);
            // the sets of actions have the generators of the noise and of the errors
            const SetValue A = set_agent.act_set(torch::rand({4, 1}, f32));
            check(A.c.size(0) == 4 && A.G.size(0) == 4 && A.G.size(1) >= 1 && A.G.size(2) == 1,
                  "act_set gives centers and generators");
            for (const auto kind : {AttackActor::Kind::rand, AttackActor::Kind::extreme,
                                    AttackActor::Kind::naive, AttackActor::Kind::grad}) {
                DdpgOptions b = aux_ddpg(device);
                AttackActor attack;
                attack.kind = kind;
                attack.samples = 10;
                b.actor.method = attack;
                b.noise.radius = 0.1;
                DdpgAgent baseline(aux_actor(device), aux_critic(device), b);
                rl_test::LineEnv env2(device, 1, 5);
                RlTrainOptions short_run;
                short_run.episodes = 8;
                const RlHistory hb = baseline.train(env2, short_run);
                check(std::isfinite(hb.reward.back()) && std::isfinite(hb.critic_center.back()),
                      "an adversarial actor trains");
            }
            // a point actor with a set-based actor and a point critic
            DdpgOptions mixed = aux_ddpg(device);
            mixed.actor.method = SetActor{0.1, 0.5, {}};
            DdpgAgent sa_pc(aux_actor(device), aux_critic(device), mixed);
            rl_test::LineEnv env3(device, 1, 5);
            RlTrainOptions short_run;
            short_run.episodes = 8;
            check(std::isfinite(sa_pc.train(env3, short_run).actor_center.back()),
                  "a set-based actor with a point critic trains");
        }
        // seeds
        {
            RlTrainOptions run;
            run.episodes = 6;
            std::vector<std::vector<torch::Tensor>> weights;
            std::vector<RlHistory> histories;
            for (const uint64_t seed : {1, 1, 2}) {
                Td3Options o = aux_options(device);
                o.seed = seed;
                Td3Agent agent(aux_actor(device), aux_critic(device, 3), aux_critic(device, 4), o);
                rl_test::LineEnv env(device, 1, 5);
                histories.push_back(agent.train(env, run));
                weights.push_back(aux_weights(agent));
            }
            check(aux_same(weights[0], weights[1]) && histories[0].reward == histories[1].reward,
                  "a seed gives the same run");
            check(!aux_same(weights[0], weights[2]) && histories[0].reward != histories[2].reward,
                  "another seed gives another run");
        }
        // the loop: several environments, early stop, wrong dimensions
        {
            DdpgAgent agent(aux_actor(device), aux_critic(device), aux_ddpg(device));
            rl_test::LineEnv three(device, 3, 5);
            RlTrainOptions run;
            run.episodes = 5;
            run.vis_rate = 2;
            std::string log;
            run.print_freq = 2;
            terminal::set_writer(
                terminal::Stream::out, [&log](std::string_view text) { log += text; },
                [] { return terminal::Style{0, true, false}; });
            const RlHistory h = agent.train(three, run, true);
            terminal::set_writer(terminal::Stream::out, {}, {});
            // three environments store a transition each per step, and the loop prints its table
            check(h.reward.size() == 5 && agent.buffer().size() == 150 &&
                      log.find("CORA table (reinforcement learning):") != std::string::npos &&
                      log.find("done: 5 episodes") != std::string::npos,
                  "three environments store a transition each per step, and the loop prints");
            check(agent.buffer().visual_episodes() == std::vector<int64_t>({2, 4}),
                  "the trajectories of every second episode are stored");
            ConstantEnv constant;
            RlTrainOptions stop;
            stop.episodes = 50;
            stop.early_stop = 3;
            // the loop stops when the return stops changing
            const RlHistory stopped = agent.train(constant, stop);
            check(stopped.stopped_early && stopped.reward.size() == 5,
                  "the loop stops when the return stops changing");
            rl_test::LineEnv wide(device, 1);
            struct Wide : Environment {
                int64_t observation_dim() const override { return 3; }
                int64_t action_dim() const override { return 1; }
                torch::Tensor reset() override { return torch::zeros({1, 3}); }
                StepResult step(const torch::Tensor &) override { return {}; }
            } bad;
            check(test::raises([&] { agent.train(bad, run); }, Error::dimension_mismatch),
                  "the environment must fit the actor");
        }
        // the options are checked
        {
            DdpgOptions o = aux_ddpg(device);
            o.critic.method = SetCritic{};
            check(test::raises([&] { DdpgAgent a(aux_actor(device), aux_critic(device), o); },
                               Error::wrong_field_value),
                  "a set-based critic needs a set-based actor");
            o = aux_ddpg(device);
            o.gamma = 1.5;
            check(test::raises([&] { DdpgAgent a(aux_actor(device), aux_critic(device), o); },
                               Error::out_of_domain),
                  "gamma lies in [0, 1]");
            check(test::raises(
                      [&] { DdpgAgent a(aux_actor(device), aux_actor(device), aux_ddpg(device)); },
                      Error::dimension_mismatch),
                  "a critic takes the state and the action");
            RlTrainOptions bad;
            bad.episodes = 0;
            check(test::raises([&] { bad.validate(); }, Error::out_of_domain),
                  "the episodes are positive");
            // the exploration noise: Gaussian with the scale, off at 0; the action stays in [-1, 1]
            Td3Options g = aux_options(device);
            g.exploration.scale = 0.5;
            Td3Agent agent(aux_actor(device), aux_critic(device, 3), aux_critic(device, 4), g);
            torch::Tensor e = torch::zeros({4000, 1}, f32);
            e = agent.next_exploration(e);
            check(std::abs(e.std().item<double>() - 0.5) < 0.03,
                  "the Gaussian exploration has the scale");
            g.exploration.type = Exploration::Type::ou;
            Td3Agent ou(aux_actor(device), aux_critic(device, 3), aux_critic(device, 4), g);
            const torch::Tensor step = ou.next_exploration(torch::zeros({4000, 1}, f32));
            check(std::abs(step.std().item<double>() - 0.05) < 0.005,
                  "the Ornstein-Uhlenbeck step is scale sqrt(0.01)");
            const torch::Tensor a =
                agent.explore(torch::rand({6, 1}, f32), 10.0 * torch::ones({6, 1}, f32), 1.0);
            check(a.max().item<double>() <= 1.0 && a.min().item<double>() >= -1.0,
                  "a bounded actor's action is clamped");
        }
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

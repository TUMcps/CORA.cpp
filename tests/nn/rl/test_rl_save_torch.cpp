// test_rl_save_torch - saving and loading a DDPG and a TD3 agent: it acts and trains on as before
//
// target values at random observations, the same benchmark (set-based return and both attacks),
// and goes on with the same updates and the same training (bit-identical on the CPU in float64,
// with the replay buffer saved); without the buffer the loaded one starts with an empty buffer;
// a file that is not an agent is refused.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// PROPERTY: an agent trained for some episodes, saved and loaded, has the same actions, values and
// PROPERTY: nn/rl/agents/agentDDPG.m:saveobj
// PROPERTY: nn/rl/agents/agentTD3.m:saveobj
// CORA: nn/rl/agents/agentDDPG.m:saveobj
// CORA: nn/rl/agents/agentTD3.m:saveobj

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/rl_train_options.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/nn/train/module.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "rl_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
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

/// The quadrocopter of three steps with CORA's rewards and the worst case over a reachable set.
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
            // the worst case of w x over the last set, w = (1, 0.01, 0)
            const torch::TensorOptions on = to_torch(R.time_point.back().center()).options();
            const Tensor w = from_torch(torch::tensor({1.0, 0.01, 0.0}, on));
            const Tensor w_neg = from_torch(torch::tensor({-1.0, -0.01, 0.0}, on));
            const double upper = R.time_point.back().support_function(w).item();
            const double lower = -R.time_point.back().support_function(w_neg).item();
            return -std::max(std::abs(lower), std::abs(upper));
        },
        [](const ReachSet<> &R) {
            return to_torch(R.time_point.front().center()).norm().item<double>() < 0.05;
        });
    return env;
}

/// Whether two tensors are equal: bit for bit on the CPU, to rounding on a GPU.
bool aux_same(const torch::Tensor &a, const torch::Tensor &b, bool exact) {
    if (exact) {
        return torch::equal(a.cpu(), b.cpu());
    }
    return (a - b).abs().max().item<double>() < 1e-10;
}

/// Whether the parameters of two modules are the same.
bool aux_same_module(const NeuralNetworkModule &a, const NeuralNetworkModule &b, bool exact) {
    const std::vector<torch::Tensor> p = a->parameters(), q = b->parameters();
    bool same = p.size() == q.size();
    for (std::size_t k = 0; same && k < p.size(); ++k) {
        same = aux_same(p[k], q[k], exact);
    }
    return same;
}

/// Whether the actors, critics and targets of two agents are the same.
bool aux_same_agent(Agent &a, Agent &b, bool exact) {
    bool same = aux_same_module(a.actor().module(), b.actor().module(), exact) &&
                aux_same_module(a.actor().target(), b.actor().target(), exact);
    for (std::size_t i = 0; i < a.num_critics(); ++i) {
        same = same && aux_same_module(a.critic(i).module(), b.critic(i).module(), exact) &&
               aux_same_module(a.critic(i).target(), b.critic(i).target(), exact);
    }
    return same;
}

/// The round trip of one trained agent: actions, values, benchmark, updates and training.
void aux_round_trip(Agent &agent, const std::string &device, const std::string &what) {
    const bool exact = device == "cpu";
    const std::string at = " (" + what + ", " + device + ")";
    const std::string path =
        (std::filesystem::temp_directory_path() / ("cora_rl_save_" + what + ".pt")).string();
    agent.save(path, true);
    const std::unique_ptr<Agent> loaded = Agent::load(path);
    check(loaded->num_critics() == agent.num_critics() &&
              loaded->buffer().size() == agent.buffer().size() &&
              loaded->tensor_options().dtype() == agent.tensor_options().dtype(),
          "load: the critics, the buffer and the dtype" + at);
    check(aux_same_agent(agent, *loaded, exact), "load: the networks and their targets" + at);
    const auto *td3 = dynamic_cast<const Td3Agent *>(&agent);
    const auto *td3_loaded = dynamic_cast<const Td3Agent *>(loaded.get());
    check(!td3 || (td3_loaded &&
                   td3_loaded->td3_options().policy_delay == td3->td3_options().policy_delay),
          "load: TD3 as TD3, with its options" + at);
    // the actions and values at random observations
    const torch::Tensor obs =
        (8.0 * torch::rand({16, 2}, torch::kFloat64) - 4.0).to(agent.tensor_options());
    const torch::Tensor a = agent.act(obs);
    check(aux_same(a, loaded->act(obs), exact), "load: the same actions" + at);
    check(aux_same(agent.critic(0).value(obs, a), loaded->critic(0).value(obs, a), exact) &&
              aux_same(agent.actor().act_target(obs), loaded->actor().act_target(obs), exact),
          "load: the same values and target actions" + at);
    // the benchmark: the set-based return and the attacked ones
    CtrlEnvironment env = aux_env(device);
    const BenchmarkResult r = benchmark(agent, env, 0.05), s = benchmark(*loaded, env, 0.05);
    check(r.reward == s.reward && r.reward_adv_naive == s.reward_adv_naive &&
              r.reward_adv_grad == s.reward_adv_grad && r.failed == s.failed,
          "load: the same benchmark" + at);
    // the same updates on the saved buffer, then the same training
    for (int k = 0; k < 4; ++k) {
        agent.update();
        loaded->update();
    }
    check(aux_same_agent(agent, *loaded, exact), "load: the same updates" + at);
    CtrlEnvironment env1 = aux_env(device), env2 = aux_env(device);
    RlTrainOptions t;
    t.episodes = 2;
    const RlHistory h1 = agent.train(env1, t), h2 = loaded->train(env2, t);
    check(h1.reward == h2.reward && h1.critic_center == h2.critic_center,
          "load: the same training" + at);
    check(aux_same_agent(agent, *loaded, exact), "load: the same networks after training" + at);
    // without the buffer: empty, the networks as they are
    agent.save(path, false);
    const std::unique_ptr<Agent> bare = Agent::load(path, device);
    check(bare->buffer().size() == 0 && aux_same(agent.act(obs), bare->act(obs), exact),
          "load: without the buffer an empty one" + at);
    std::remove(path.c_str());
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    // the random inputs come from a fixed seed
    torch::manual_seed(4);
    for (const std::string &device : rl_test::devices()) {
        const auto f64 = torch::TensorOptions().dtype(torch::kFloat64).device(device);
        const NeuralNetwork actor =
            rl_test::random_network({2, 8, 1}, {Activation::relu, Activation::tanh}, 2, f64);
        const NeuralNetwork critic =
            rl_test::random_network({3, 8, 1}, {Activation::relu, Activation::identity}, 5, f64);
        RlTrainOptions t;
        t.episodes = 3;
        // set-based DDPG
        DdpgOptions d;
        d.batch_size = 4, d.buffer_size = 100, d.device = device;
        d.actor.method = SetActor{};
        d.critic.method = SetCritic{};
        DdpgAgent ddpg(actor, critic, d);
        CtrlEnvironment env = aux_env(device);
        ddpg.train(env, t);
        aux_round_trip(ddpg, device, "ddpg");
        // point-based TD3 with the policy delay and the smoothing on the action, by SGD
        Td3Options o;
        o.batch_size = 4, o.buffer_size = 100, o.device = device, o.policy_delay = 2;
        o.target_noise_on = TargetNoise::action;
        o.critic.optim = OptimizerOptions::sgd(1e-3, 0.9);
        Td3Agent td3(
            actor, critic,
            rl_test::random_network({3, 8, 1}, {Activation::relu, Activation::identity}, 6, f64),
            o);
        CtrlEnvironment env3 = aux_env(device);
        td3.train(env3, t);
        aux_round_trip(td3, device, "td3");
    }
    // an agent of another class does not save: the file would load as a DdpgAgent
    {
        struct OwnAgent : DdpgAgent {
            using DdpgAgent::DdpgAgent;
        };
        const auto f64 = torch::TensorOptions().dtype(torch::kFloat64);
        DdpgOptions d;
        d.batch_size = 4, d.buffer_size = 100;
        OwnAgent own(
            rl_test::random_network({2, 8, 1}, {Activation::relu, Activation::tanh}, 2, f64),
            rl_test::random_network({3, 8, 1}, {Activation::relu, Activation::identity}, 5, f64),
            d);
        const std::string own_path =
            (std::filesystem::temp_directory_path() / "cora_rl_save_own.pt").string();
        check(test::raises([&] { own.save(own_path); }, Error::not_supported),
              "save: an agent of another class is refused");
        check(!std::filesystem::exists(own_path), "save: and no file is written");
    }
    // a file that is not an agent
    const std::string junk =
        (std::filesystem::temp_directory_path() / "cora_rl_save_junk.pt").string();
    std::ofstream(junk) << "not an agent";
    check(test::raises([&] { (void)Agent::load(junk); }, Error::wrong_value),
          "load: a file that is not an agent");
    std::remove(junk.c_str());
    return test::finish("rl save and load (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

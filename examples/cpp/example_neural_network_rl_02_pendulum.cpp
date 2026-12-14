// example_neural_network_rl_02_pendulum - point-based and set-based TD3 on the inverted pendulum
//
// CORA's second benchmark of set-based reinforcement learning (Wendl, Koller, Ladner, Althoff, TMLR
// 2026): an inverted pendulum (x1' = x2, x2' = g / l sin(x1) + 15 u / (m l^2)) is to be stabilized
// upright from any angle by a network that sees angle and angular velocity. TD3 (two critics, the
// smaller one as the target, noise on the target) trains a point-based agent (PA-PC) and one with
// set-based actor and critic (SA-SC, omega 0.5) from the same initial networks, then both are
// evaluated against perturbations of the observation: the lower bound of the return from the
// reachable sets of the closed loop, and the returns under the naive and the gradient attack of
// Pattanaik et al. The default is a short run (60 episodes, smaller networks); --paper runs the 300
// episodes and the networks of CORA's example. --device cuda trains on the GPU. Where the
// reachability analysis of the closed loop fails (the linearization error explodes for the
// perturbed observations), the lower bound reads "failed" instead of CORA's reward -1e8.
//
// Syntax:
//           build/examples/cpp/example_neural_network_rl_02_pendulum [--paper] [--device cuda]
//
// Outputs:
//           the returns, and the lower bound and attacked returns per perturbation
//
// See also: example_neural_network_rl_01_quadrocopter, docs/nn_rl.md
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/backend/torch.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/exploration.h"
#include "cora/nn/rl/options/rl_train_options.h"
#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/rl/options/td3_options.h"
#include "cora/sets/zonotope/zonotope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numbers>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::nn;
using namespace cora::nn::rl;
using namespace cora::tensor;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

/// A dense network of the given widths with CORA's glorot initialization.
NeuralNetwork new_network(const std::vector<int64_t> &sizes, const std::vector<AnyLayer> &acts,
                          uint64_t seed) {
    std::vector<AnyLayer> layers;
    for (std::size_t k = 1; k < sizes.size(); ++k) {
        layers.push_back(Linear(from_torch(torch::zeros({sizes[k], sizes[k - 1]}, torch::kFloat32)),
                                from_torch(torch::zeros({sizes[k]}, torch::kFloat32))));
        if (k - 1 < acts.size()) {
            layers.push_back(acts[k - 1]);
        }
    }
    return NeuralNetwork(layers).init_weights("glorot", seed);
}

/// The mean of the last `count` entries.
double tail_mean(const std::vector<double> &x, std::size_t count) {
    double sum = 0.0;
    const std::size_t from = x.size() > count ? x.size() - count : 0;
    for (std::size_t i = from; i < x.size(); ++i) {
        sum += x[i];
    }
    return sum / double(x.size() - from);
}


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    const BackendScope backend_scope("torch");


    // Parameters ----------------------------------------------------------------------------------

    bool paper = false;
    std::string device = "cpu";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--paper") == 0) {
            paper = true;
        }
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = argv[++i];
        }
    }
    if (device.rfind("cuda", 0) == 0 && !torch::cuda::is_available()) {
        std::cout << "no GPU: running on the CPU\n";
        device = "cpu";
    }
    const int64_t episodes = paper ? 300 : 60;


    // Environment ---------------------------------------------------------------------------------

    const double m = 1.0, l = 1.0, g = 9.81;
    NonlinearSys plant(
        [=](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[1], g / l * sin(x[0]) + 15.0 / (m * l * l) * u[0]};
        },
        2, 1);
    EnvOptions env_options;
    env_options.x0_inf = {-std::numbers::pi, 0.0};
    env_options.x0_sup = {std::numbers::pi, 0.0};
    env_options.initial = EnvOptions::Initial::uniform;
    env_options.dt = 0.1, env_options.time_step = 0.05, env_options.max_step = 0.01;
    env_options.max_steps = 30, env_options.device = device;
    env_options.reach.time_step = 0.025;
    CtrlEnvironment env(
        plant,
        // the reward of a step: minus the distance and a little of the velocity at its end
        [](const torch::Tensor &x, const torch::Tensor &) {
            const torch::Tensor last = x.select(1, x.size(1) - 1);
            return -(last.select(1, 0).abs() + 0.01 * last.select(1, 1).abs());
        },
        // the goal (CORA's collision check): angle and velocity within 0.05 at all sampled times
        [](const torch::Tensor &x) { return (x.slice(2, 0, 2).abs() < 0.05).all(2).all(1); },
        env_options);
    // the same for sets: the worst case of x1 + 0.01 x2 over the reachable set at the end
    env.set_set_functions(
        [](const ReachSet<> &R) {
            // the directions on the device of the sets (the environment's)
            const Zonotope &last = R.time_point.back();
            const torch::TensorOptions on = to_torch(last.center()).options();
            const Tensor w = from_torch(torch::tensor({1.0, 0.01, 0.0}, on));
            const Tensor w_negative = from_torch(torch::tensor({-1.0, -0.01, 0.0}, on));
            return -std::max(std::abs(-last.support_function(w_negative).item()),
                             std::abs(last.support_function(w).item()));
        },
        [](const ReachSet<> &R) {
            return to_torch(R.time_point.front().center()).norm().item<double>() < 0.05;
        });


    // Agents --------------------------------------------------------------------------------------

    const int64_t w1 = paper ? 64 : 32, w2 = paper ? 32 : 16;
    const NeuralNetwork actor = new_network({2, w1, w2, 1}, {ReLU(), ReLU(), Tanh()}, 1);
    const NeuralNetwork critic1 = new_network({3, w1, w2, 1}, {ReLU(), ReLU()}, 2);
    const NeuralNetwork critic2 = new_network({3, w1, w2, 1}, {ReLU(), ReLU()}, 3);
    Td3Options point;
    point.gamma = 0.99, point.tau = 0.005, point.batch_size = 64, point.device = device;
    point.exploration = {Exploration::Type::gaussian, 0.1, 1.0};
    point.target_noise = 0.2;
    point.noise.radius = 0.1;
    Td3Options set = point;
    // the lines held: the exact gradient of the log size saturates tanh (docs/nn_rl.md)
    SetPropagation held;
    held.exact_backprop = false;
    set.actor.method = SetActor{0.1, 0.5, held};
    set.critic.method = SetCritic{0.01, held};
    Td3Agent point_agent(actor, critic1, critic2, point), set_agent(actor, critic1, critic2, set);


    // Training ------------------------------------------------------------------------------------

    RlTrainOptions run;
    run.episodes = episodes;
    for (Agent *agent : {static_cast<Agent *>(&point_agent), static_cast<Agent *>(&set_agent)}) {
        const RlHistory h = agent->train(env, run);
        std::printf("%-6s %lld episodes in %5.1fs, return of the last 10 episodes %8.2f\n",
                    agent_label(*agent).c_str(), static_cast<long long>(episodes), h.train_time,
                    tail_mean(h.reward, 10));
    }


    // Evaluation ----------------------------------------------------------------------------------

    const std::vector<double> epsilons = {0.0, 0.05, 0.1};
    const Comparison c = compare_agents({&point_agent, &set_agent}, env, epsilons);
    std::printf("\n%-6s %7s %12s %12s %12s\n", "agent", "epsilon", "lower bound", "naive attack",
                "grad attack");
    for (std::size_t k = 0; k < c.labels.size(); ++k) {
        for (std::size_t e = 0; e < epsilons.size(); ++e) {
            // a failed reachability analysis is reported, not averaged in as CORA's -1e8
            char bound[32] = "failed";
            if (!c.failed[k][e]) {
                std::snprintf(bound, sizeof bound, "%.2f", c.reward[k][e]);
            }
            std::printf("%-6s %7.2f %12s %12.2f %12.2f\n", c.labels[k].c_str(), epsilons[e], bound,
                        c.reward_adv_naive[k][e], c.reward_adv_grad[k][e]);
        }
    }

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

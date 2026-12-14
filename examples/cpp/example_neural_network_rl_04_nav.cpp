// example_neural_network_rl_04_nav - does set-based training give a controller that can be verified
//
// The navigation task NAV of the ARCH-COMP AINNCS category (CORA's example_neuralNet_reach_11_NAV):
// a robot x' = (x3 cos x4, x3 sin x4, u1, u2) starts in [2.9, 3.1]^2 at rest, must be in the goal
// [-0.5, 0.5]^2 at t = 6 and never in the obstacle [1, 2]^2. A point-based and a set-based DDPG
// agent train on it from the same weights; then NeurNetContrSys::verify checks each trained
// controller, and the shipped network of Wendl et al. (set-trained) is verified as a reference.
// The seed 8 was chosen to show the contrast (set-based verified, point-based not); the results
// vary across seeds (docs/nn_rl.md has the rates). --paper trains longer and verifies deeper;
// --device cuda trains on the GPU. The verdicts are from the CPU: on CUDA the runs differ, as RL
// amplifies last-bit floating point differences between devices (seed 8: both falsified there).
//
// Syntax:
//           example_neural_network_rl_04_nav [--paper] [--device cuda] [--seed 8]
//
// Outputs:
//           per agent the return, the verdict, the training and the verification time
//
// See also: example_neural_network_rl_01_quadrocopter, benchmark_neur_net_contr_reach_nav
//
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_neur_net.h"
#include "cora/cora.h"
#include "cora/global/backend/torch.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/options/nn_options.h"
#include "cora/nn/rl/agent.h"
#include "cora/nn/rl/environment.h"
#include "cora/nn/rl/evaluate.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/ddpg_options.h"
#include "cora/nn/rl/options/exploration.h"
#include "cora/nn/rl/options/rl_train_options.h"
#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/train/options/optimizer_options.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::nn;
using namespace cora::nn::rl;
using namespace cora::tensor;
using namespace cora::specification;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

/// A dense network of the given widths with Glorot-uniform weights and zero biases (the same
/// numbers as the Python example's, from a seeded generator).
NeuralNetwork new_network(const std::vector<int64_t> &sizes, const std::vector<AnyLayer> &acts,
                          uint64_t seed) {
    torch::Generator generator = torch::make_generator<torch::CPUGeneratorImpl>(seed);
    std::vector<AnyLayer> layers;
    for (std::size_t k = 1; k < sizes.size(); ++k) {
        const double scale = std::sqrt(6.0 / double(sizes[k] + sizes[k - 1]));
        const torch::Tensor W =
            (2 * torch::rand({sizes[k], sizes[k - 1]}, generator, torch::kFloat32) - 1) * scale;
        layers.push_back(
            Linear(from_torch(W), from_torch(torch::zeros({sizes[k]}, torch::kFloat32))));
        if (k - 1 < acts.size()) {
            layers.push_back(acts[k - 1]);
        }
    }
    return NeuralNetwork(layers);
}

/// The network on the default backend, as verify wants it (the agent's is a torch network).
NeuralNetwork to_default(const NeuralNetwork &nn) {
    std::vector<AnyLayer> layers;
    for (const AnyLayer &layer : nn.layers()) {
        // a linear layer's weights copied to the default backend, an activation as it is
        if (!layer.is_linear()) {
            layers.push_back(layer);
            continue;
        }
        const Layer &map = layer.map();
        layers.emplace_back(Linear(Tensor::from_data(map.W.data(), map.W.shape()),
                                   Tensor::from_data(map.b.data(), map.b.shape())));
    }
    return NeuralNetwork(layers);
}

/// The mean return of the agent's actions without exploration from the initial set.
double mean_return(const Agent &agent, CtrlEnvironment &env) {
    torch::NoGradGuard no_grad;
    torch::Tensor obs = env.reset();
    torch::Tensor total = torch::zeros({env.num_envs()}, obs.options());
    torch::Tensor active = torch::ones({env.num_envs()}, obs.options().dtype(torch::kBool));
    // every environment runs until it ends
    while (active.any().item<bool>()) {
        const StepResult step = env.step(agent.act(obs));
        total += step.reward.to(total.options()) * active.to(total.scalar_type());
        active = active & ~(step.terminated | step.truncated);
        obs = step.observation;
    }
    return total.mean().item<double>();
}

/// The verdict and the time of verify on the closed loop of the network (goal at t = 6, the
/// obstacle all the time), as the benchmark of the AINNCS category sets it up.
std::pair<Verdict, double> verify_nav(const NonlinearSys &plant, const NeuralNetwork &net,
                                      int depth) {
    // verification runs on the default backend with the benchmark's settings
    const BackendScope scope("eigen");
    using cora::bench::box_polytope;
    const NeurNetContrSys sys(plant, to_default(net), 0.2);
    const double inf = cora::bench::kInf;
    const TimedSpecifications specs{
        {Specification::safe_set(box_polytope({-0.5, -0.5, -inf, -inf}, {0.5, 0.5, inf, inf})),
         std::make_pair(6.0, 6.0)},
        {Specification::unsafe_set(box_polytope({1, 1, -inf, -inf}, {2, 2, inf, inf}))}};
    const ClosedLoopOptions options =
        cora::bench::loop_options(0.1, 2, 1, 10, 0, 0, PolyMethod::regression);
    Rng rng(1);
    const auto start = std::chrono::steady_clock::now();
    Verdict verdict = Verdict::unknown;
    try {
        verdict = sys.verify(cora::bench::box_zonotope({2.9, 2.9, 0, 0}, {3.1, 3.1, 0, 0}),
                             std::nullopt, 6.0, options, specs, 20, rng, {.depth = depth})
                      .verdict;
    } catch (const Error &) { // NOLINT(bugprone-empty-catch): not verified is the answer
        // the reach of a controller that is far from safe can break down: not verified
    }
    return {verdict,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()};
}


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    // Parameters ----------------------------------------------------------------------------------

    bool paper = false;
    std::string device = "cpu";
    // chosen to show the contrast; the results vary across seeds
    uint64_t seed = 8;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--paper") == 0) {
            paper = true;
        }
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = argv[++i];
        }
        if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = std::stoull(argv[++i]);
        }
    }
    const BackendScope backend_scope("torch");
    if (device.rfind("cuda", 0) == 0 && !torch::cuda::is_available()) {
        std::printf("no GPU: running on the CPU\n");
        device = "cpu";
    }
    const int64_t episodes = paper ? 300 : 100;
    const int depth = paper ? 9 : 4;


    // Environment ---------------------------------------------------------------------------------

    const NonlinearSys plant(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[2] * cos(x[3]), x[2] * sin(x[3]), u[0] + 0.0 * x[0],
                                     u[1] + 0.0 * x[0]};
        },
        4, 2);
    EnvOptions env_options;
    env_options.x0_inf = {2.9, 2.9, 0.0, 0.0};
    env_options.x0_sup = {3.1, 3.1, 0.0, 0.0};
    env_options.initial = EnvOptions::Initial::uniform;
    env_options.dt = 0.2, env_options.time_step = 0.1, env_options.max_step = 0.1;
    env_options.max_steps = 30, env_options.num_envs = 8, env_options.device = device;
    env_options.seed = seed;
    // the obstacle: the position inside [1, 2]^2 at a sampled time
    const auto inside = [](const torch::Tensor &x) {
        return ((x.slice(2, 0, 2) >= 1.0) & (x.slice(2, 0, 2) <= 2.0)).all(2);
    };
    CtrlEnvironment env(
        plant,
        // the progress to the goal in the step, a bonus in the goal, a penalty in the obstacle
        [&](const torch::Tensor &x, const torch::Tensor &) {
            const torch::Tensor first = x.select(1, 0).slice(1, 0, 2);
            const torch::Tensor last = x.select(1, x.size(1) - 1).slice(1, 0, 2);
            const torch::Tensor goal = (last.abs() <= 0.5).all(1).to(x.scalar_type());
            const torch::Tensor hit = inside(x).any(1).to(x.scalar_type());
            return 5.0 * (first.norm(2, 1) - last.norm(2, 1)) - 0.05 * last.norm(2, 1) + goal -
                   20.0 * hit;
        },
        [&](const torch::Tensor &x) { return inside(x).any(1); }, env_options);


    // Agents --------------------------------------------------------------------------------------

    const int64_t w = paper ? 64 : 32;
    const NeuralNetwork actor = new_network({4, w, w, 2}, {ReLU(), ReLU(), Tanh()}, seed);
    const NeuralNetwork critic = new_network({6, w, w, 1}, {ReLU(), ReLU()}, seed + 1);
    DdpgOptions point;
    point.gamma = 0.95, point.tau = 0.01, point.batch_size = 64, point.device = device;
    point.exploration = {Exploration::Type::gaussian, 0.3, 0.97};
    point.noise.radius = 0.1;
    point.actor.optim = OptimizerOptions::adam(1e-3);
    point.seed = seed;
    DdpgOptions set = point;
    // the lines held and small size weights: the exact gradient of the log size saturates tanh
    SetPropagation held;
    held.exact_backprop = false;
    set.actor.method = SetActor{0.003, 0.5, held};
    set.critic.method = SetCritic{0.0003, held};
    DdpgAgent point_agent(actor, critic, point), set_agent(actor, critic, set);


    // Training and verification -------------------------------------------------------------------

    RlTrainOptions run;
    run.episodes = episodes;
    std::printf("NAV, seed %llu, %lld episodes, verify splits to depth %d\n\n",
                static_cast<unsigned long long>(seed), static_cast<long long>(episodes), depth);
    std::printf("%-22s %10s %10s %10s %12s\n", "controller", "return", "verdict", "train time",
                "verify time");
    for (Agent *agent : {static_cast<Agent *>(&point_agent), static_cast<Agent *>(&set_agent)}) {
        const RlHistory history = agent->train(env, run);
        const double ret = mean_return(*agent, env);
        const auto [verdict, seconds] =
            verify_nav(plant, agent->actor_network().to(DType::float64, "cpu"), depth);
        std::printf("%-22s %10.2f %10s %8.1f s %10.1f s\n", agent_label(*agent).c_str(), ret,
                    cora::bench::verdict_name(verdict), history.train_time, seconds);
    }
    // the network of Wendl et al. that is shipped with the benchmark, as the reference
    const auto [verdict, seconds] = verify_nav(plant, cora::bench::load_network("nav_set"), 9);
    std::printf("%-22s %10s %10s %10s %10.1f s\n", "shipped (set-trained)", "-",
                cora::bench::verdict_name(verdict), "-", seconds);

    // example completed
    return 0;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

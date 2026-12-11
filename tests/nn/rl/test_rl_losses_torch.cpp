// test_rl_losses_torch - the targets, the soft update and the losses of an actor-critic update
//
// tau source + (1 - tau) target; the volume loss is CORA's mean of the sum of log(2 r) and its
// gradient sign(G) / (B r), zero where r = 0; the gradients of the critic's loss (points and sets),
// of the actor's loss with a point critic and the gradient of the set-based actor against a set
// critic (the combination of the center's gradient, (1 - omega) eta / noise of the generators'
// gradient through the critic and omega eta / noise of the size's gradient, which is CORA's
// backpropZonotopeBatch combination) agree with float64 finite differences; CORA's custom backward
// pass with exact_backprop gives autograd's gradients, and with held lines (exact_backprop false)
// autograd's through the detached lines; the attacks stay in the noise ball, are
// seeded, and never leave the observation at a higher value of the critic.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   01-December-2026
// Reviewed:      ---

// CORA authors: Manuel Wendl
// PROPERTY: the temporal-difference target is r + (1 - done) gamma q; the soft update is
// PROPERTY: nn/rl/@critic/train.m
// PROPERTY: nn/rl/@actor/train.m
// PROPERTY: nn/rl/@critic/getPolicyGradient.m
// PROPERTY: nn/rl/agents/@agentRL/computeAdversarialAttack.m
// CORA: nn/rl/@critic/train.m
// CORA: nn/rl/@actor/train.m
// CORA: nn/rl/@critic/getPolicyGradient.m
// CORA: nn/rl/agents/@agentRL/computeAdversarialAttack.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/nn/rl/losses.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/noise.h"
#include "cora/nn/rl/options/set_propagation.h"
#include "cora/nn/rl/replay_buffer.h"
#include "cora/nn/train/module.h"
#include "rl_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Network = NeuralNetworkModule;

/// A module of float64 weights, on the device.
Network aux_module(const NeuralNetwork &nn) { return Network(nn); }

/// The gradients of a scalar function of the module's parameters by autograd.
std::vector<torch::Tensor> aux_autograd(const Network &module,
                                        const std::function<torch::Tensor()> &f) {
    const torch::Tensor value = f();
    return torch::autograd::grad({value}, module->parameters(), {}, false, false, true);
}

/// The gradients of the function by central finite differences in float64, entry by entry.
std::vector<torch::Tensor> aux_fd(const Network &module, const std::function<torch::Tensor()> &f) {
    std::vector<torch::Tensor> out;
    const double h = 1e-6; // NOLINT(tolerance): the step of the finite differences
    for (torch::Tensor &p : module->parameters()) {
        torch::Tensor g = torch::zeros_like(p);
        torch::Tensor flat = p.view({-1}), gf = g.view({-1});
        for (int64_t i = 0; i < flat.numel(); ++i) {
            torch::NoGradGuard no_grad;
            const double x = flat[i].item<double>();
            flat[i] = x + h;
            const double up = f().item<double>();
            flat[i] = x - h;
            const double down = f().item<double>();
            flat[i] = x;
            gf[i] = (up - down) / (2 * h);
        }
        out.push_back(g);
    }
    return out;
}

/// The largest difference between two lists of gradients (undefined entries are zero).
double aux_gap(const std::vector<torch::Tensor> &a, const std::vector<torch::Tensor> &b) {
    double gap = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const torch::Tensor x = a[i].defined() ? a[i] : torch::zeros_like(b[i]);
        const torch::Tensor y = b[i].defined() ? b[i] : torch::zeros_like(a[i]);
        gap = std::max(gap, (x - y).abs().max().item<double>());
    }
    return gap;
}

/// The batch of a problem: states, actions of the actor's set, rewards, flags.
struct Problem {
    NeuralNetwork actor_nn, critic_nn;
    Batch batch;
    torch::Tensor target;
    Noise noise;
};

Problem aux_problem(const std::string &device) {
    const auto options = torch::TensorOptions().dtype(torch::kDouble).device(device);
    // the problem: networks and one batch
    Problem p{
        rl_test::random_network({2, 6, 1}, {Activation::relu, Activation::tanh}, 3, options),
        rl_test::random_network({3, 6, 1}, {Activation::relu, Activation::identity}, 4, options),
        {},
        {},
        {}};
    torch::Generator g = torch::make_generator<torch::CPUGeneratorImpl>(5);
    const int64_t B = 5;
    p.batch.state = torch::rand({B, 2}, g, torch::kDouble).to(options);
    p.batch.action = (2.0 * torch::rand({B, 1}, g, torch::kDouble) - 1.0).to(options);
    p.batch.reward = torch::randn({B}, g, torch::kDouble).to(options);
    p.batch.next_state = torch::rand({B, 2}, g, torch::kDouble).to(options);
    p.batch.terminated = torch::zeros({B}, options);
    p.target = torch::randn({B, 1}, g, torch::kDouble).to(options);
    p.noise.radius = 0.1;
    return p;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    // the random inputs come from a fixed seed
    torch::manual_seed(4);
    for (const std::string &device : rl_test::devices()) {
        const auto options = torch::TensorOptions().dtype(torch::kDouble).device(device);

        // the target, the soft update, the volume loss
        {
            const torch::Tensor r = torch::tensor({1.0, 2.0}, options),
                                d = torch::tensor({0.0, 1.0}, options),
                                q = torch::tensor({{10.0}, {20.0}}, options);
            const torch::Tensor y = td_target(r, d, q, 0.9);
            check(std::abs(y[0][0].item<double>() - 10.0) < 1e-12 &&
                      std::abs(y[1][0].item<double>() - 2.0) < 1e-12,
                  "td_target is r + (1 - done) gamma q");
            Problem p = aux_problem(device);
            // a soft update moves the target toward the source
            NeuralNetworkModule source(p.critic_nn);
            NeuralNetworkModule target(rl_test::random_network(
                {3, 6, 1}, {Activation::relu, Activation::identity}, 11, options));
            const std::vector<torch::Tensor> before = target->parameters(),
                                             from = source->parameters();
            std::vector<torch::Tensor> old;
            for (auto &t : before) {
                old.push_back(t.detach().clone());
            }
            for (auto &s : from) {
                s.detach().mul_(2.0);
            }
            soft_update(target, source, 0.25);
            // soft_update is tau source + (1 - tau) target
            double gap = 0.0;
            for (std::size_t k = 0; k < old.size(); ++k) {
                gap = std::max(gap, (target->parameters()[k] - (0.25 * from[k] + 0.75 * old[k]))
                                        .abs()
                                        .max()
                                        .item<double>());
            }
            check(gap < 1e-12, "soft_update is tau source + (1 - tau) target");
            torch::Tensor G = torch::randn({4, 3, 2}, options);
            G[2].zero_();
            G.set_requires_grad(true);
            const torch::Tensor v = volume_loss(G);
            const torch::Tensor radius = G.detach().abs().sum(1);
            double expected = 0.0;
            for (int64_t b = 0; b < 4; ++b) {
                for (int64_t k = 0; k < 2; ++k) {
                    if (radius[b][k].item<double>() > 0) {
                        expected += std::log(2 * radius[b][k].item<double>());
                    }
                }
            }
            // volume_loss is the mean of the sum of log(2 r)
            check(std::abs(v.item<double>() - expected / 4.0) < 1e-12,
                  "volume_loss is the mean of the sum of log(2 r)");
            v.backward();
            const torch::Tensor want =
                G.detach().sign() / (4.0 * radius.unsqueeze(1).clamp_min(1e-300));
            check((G.grad()[0] - want[0]).abs().max().item<double>() < 1e-12 &&
                      G.grad()[2].abs().max().item<double>() == 0.0,
                  "the gradient of the volume loss is sign(G) / (B r), zero for a zero set");
            // a set of radius 1e-40 in float32 is a point: no inf in the value or the gradient
            torch::Tensor tiny = torch::full(
                {2, 3, 2}, 1e-40, torch::TensorOptions().dtype(torch::kFloat32).device(device));
            tiny.set_requires_grad(true);
            volume_loss(tiny).backward();
            check(std::isfinite(volume_loss(tiny).item<double>()) &&
                      tiny.grad().abs().max().item<double>() == 0.0,
                  "the volume loss of a collapsed set is 0 with a zero gradient");
        }

        // the critic's loss against finite differences
        for (const bool set : {false, true}) {
            Problem p = aux_problem(device);
            const Network critic = aux_module(p.critic_nn);
            Network actor = aux_module(p.actor_nn);
            Batch batch = p.batch;
            CriticMethod method = PointCritic{};
            SetPropagation autograd;
            autograd.custom_backward = false, autograd.exact_backprop = true;
            if (set) {
                // the set-based critic with autograd propagation
                method = SetCritic{0.05, autograd};
                const SetValue A = evaluate_set(actor->network(), batch.state,
                                                noise_generators(p.noise, 2, 5, options), autograd);
                batch.action = A.c.detach();
                batch.action_gens = A.G.detach();
            }
            const auto f = [&] {
                return critic_loss(critic->network(), batch, p.target, p.noise, method).total;
            };
            const double gap = aux_gap(aux_autograd(critic, f), aux_fd(critic, f));
            check(gap < 1e-6, std::string("the gradient of the ") + (set ? "set-based" : "point") +
                                  " critic loss matches finite differences on " + device +
                                  ", gap " + std::to_string(gap));
            if (set) {
                // CORA's custom backward pass with exact_backprop is autograd's gradient
                SetCritic custom{0.05, autograd};
                custom.propagation.custom_backward = true;
                const auto g = [&] {
                    return critic_loss(critic->network(), batch, p.target, p.noise, custom).total;
                };
                check(aux_gap(aux_autograd(critic, f), aux_autograd(critic, g)) < 1e-8,
                      "the custom backward pass of the critic gives autograd's gradient");
            }
        }

        // the actor's loss
        {
            Problem p = aux_problem(device);
            const Network critic = aux_module(p.critic_nn), actor = aux_module(p.actor_nn);
            const torch::Tensor &state = p.batch.state;
            SetPropagation autograd;
            autograd.custom_backward = false, autograd.exact_backprop = true;
            const auto point = [&] {
                return actor_loss(actor->network(), critic->network(), state, p.noise, PointActor{},
                                  PointCritic{})
                    .total;
            };
            // the gradient of the point actor's loss matches finite differences
            check(aux_gap(aux_autograd(actor, point), aux_fd(actor, point)) < 1e-6,
                  "the gradient of the point actor's loss matches finite differences");
            const SetActor set{0.1, 0.5, autograd};
            const auto with_point_critic = [&] {
                return actor_loss(actor->network(), critic->network(), state, p.noise, set,
                                  PointCritic{})
                    .total;
            };
            check(aux_gap(aux_autograd(actor, with_point_critic),
                          aux_fd(actor, with_point_critic)) < 1e-6,
                  "the gradient of the set-based actor's loss with a point critic matches finite "
                  "differences");
            // set-based actor against a set critic: minus the value plus the two weighed sizes
            const SetCritic set_critic{0.01, autograd};
            const double scale = p.noise.scale(), s1 = (1 - set.omega) * set.eta / scale,
                         k = set.eta * set.omega / scale;
            const torch::Tensor G0 = noise_generators(p.noise, 2, 5, options);
            // the objective written out with autograd-differentiable pieces
            const auto objective = [&] {
                const SetValue A = evaluate_set(actor->network(), state, G0, autograd);
                const torch::Tensor Gc = torch::cat({pad_generators(G0, A.G.size(1)), A.G}, 2);
                const SetValue Q =
                    evaluate_set(critic->network(), torch::cat({state, A.c}, 1), Gc, autograd);
                return -Q.c.mean() + s1 * volume_loss(Q.G) + k * volume_loss(A.G);
            };
            const auto both = [&] {
                return actor_loss(actor->network(), critic->network(), state, p.noise, set,
                                  set_critic)
                    .total;
            };
            const double gap = aux_gap(aux_autograd(actor, both), aux_fd(actor, objective));
            check(gap < 1e-5, "the set-based actor's gradient against a set critic is that of its "
                              "objective, gap " +
                                  std::to_string(gap));
            // held lines (exact_backprop false): autograd's actor gradient is the custom pass's
            SetPropagation held = autograd;
            held.exact_backprop = false;
            const auto held_loss = [&](bool custom) {
                SetPropagation h = held;
                h.custom_backward = custom;
                return actor_loss(actor->network(), critic->network(), state, p.noise,
                                  SetActor{0.1, 0.5, h}, SetCritic{0.01, h})
                    .total;
            };
            const auto by_autograd = aux_autograd(actor, [&] { return held_loss(false); });
            const auto by_custom = aux_autograd(actor, [&] { return held_loss(true); });
            const double held_gap = aux_gap(by_autograd, by_custom);
            check(held_gap < 1e-10 && aux_gap(by_autograd, aux_autograd(actor, both)) > 1e-6,
                  "with held lines autograd's actor gradient is the custom pass's (not the exact "
                  "one), gap " +
                      std::to_string(held_gap));
        }

        // the attacks
        {
            Problem p = aux_problem(device);
            p.noise.radius = 0.05;
            const torch::Tensor &x = p.batch.state;
            for (const auto kind : {AttackActor::Kind::rand, AttackActor::Kind::extreme,
                                    AttackActor::Kind::naive, AttackActor::Kind::grad}) {
                AttackActor attack;
                attack.kind = kind;
                attack.samples = 30;
                // an attack stays in the noise ball
                torch::Generator g1 = torch::make_generator<torch::CPUGeneratorImpl>(9),
                                 g2 = torch::make_generator<torch::CPUGeneratorImpl>(9);
                const torch::Tensor a =
                    attack_observation(attack, p.noise, x, p.actor_nn, p.critic_nn, g1);
                const torch::Tensor b =
                    attack_observation(attack, p.noise, x, p.actor_nn, p.critic_nn, g2);
                check((a - x).abs().max().item<double>() <= 0.05 + 1e-12,
                      "an attack stays in the noise ball");
                check(torch::equal(a, b), "an attack is seeded");
                if (kind == AttackActor::Kind::extreme) {
                    check(((a - x).abs() - 0.05).abs().max().item<double>() < 1e-12,
                          "an extreme attack is a corner of the ball");
                }
                if (kind == AttackActor::Kind::naive || kind == AttackActor::Kind::grad) {
                    // the attacked observation is valued no higher than the observation
                    torch::NoGradGuard no_grad;
                    const auto value = [&](const torch::Tensor &s) {
                        return to_torch(p.critic_nn.evaluate(from_torch(
                            torch::cat({s, to_torch(p.actor_nn.evaluate(from_torch(s)))}, 1))));
                    };
                    check((value(a) <= value(x) + 1e-12).all().item<bool>(),
                          "the attack never raises the critic's value");
                }
            }
        }
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //

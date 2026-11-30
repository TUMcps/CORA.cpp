// priv_losses - the losses of the critic and the actor, the targets and the attacks
//
// See cora/nn/rl/losses.h. The set-based actor sends the generators of the action set through the
// critic with a gradient scaled by (1 - omega) eta / noise (a scaled identity for the backward
// pass), and adds omega eta / noise times the size of the action set: the gradients that CORA's
// backpropZonotopeBatch combines by hand. The critic's value set size has the weight 1 in the
// actor's gradient to the action's center, as CORA's getPolicyGradient.
//
// Syntax:   RlLoss l = actor_loss(actor, critic, state, noise, SetActor{}, SetCritic{});
// See also: cora/nn/rl/losses.h
// References:
//    [1] M. Wendl, L. Koller, T. Ladner, M. Althoff. "Training verifiably robust agents using
//        set-based reinforcement learning", Transactions on Machine Learning Research, 2026.
//    [2] A. Pattanaik, Z. Tang, S. Liu, G. Bommannan, G. Chowdhary. "Robust deep reinforcement
//        learning with adversarial attacks", AAMAS 2018.
//
// CORA: nn/rl/@critic/train.m
// CORA: nn/rl/@critic/getPolicyGradient.m
// CORA: nn/rl/@actor/train.m
// CORA: nn/rl/agents/@agentRL/computeAdversarialAttack.m
// CORA authors: Manuel Wendl
// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "cora/nn/rl/losses.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"
#include "cora/nn/train/custom_backward.h"

#include <ATen/ATen.h>

#include <limits>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The values of a network at the rows x, with the graph.
torch::Tensor aux_values(const NeuralNetwork &net, const torch::Tensor &x) {
    return to_torch(net.evaluate(from_torch(x)));
}

/// A scalar zero of the type of `like` (the size term of a point loss).
torch::Tensor aux_zeros_like_scalar(const torch::Tensor &like) {
    return torch::zeros({}, like.options());
}

/// Beta(alpha, beta) samples of a shape, as two gamma variables, from the CPU generator, then on
/// the device of `like`.
torch::Tensor aux_beta(const AttackActor &attack, c10::IntArrayRef shape, const torch::Tensor &like,
                       torch::Generator &generator) {
    const auto cpu = like.options().device(torch::kCPU);
    const torch::Tensor a = at::_standard_gamma(torch::full(shape, attack.alpha, cpu), generator);
    const torch::Tensor b = at::_standard_gamma(torch::full(shape, attack.beta, cpu), generator);
    return (a / (a + b)).to(like.device());
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The pieces --------------------------------------------------------------------------------------

SetValue evaluate_set(const NeuralNetwork &net, const torch::Tensor &c, const torch::Tensor &G,
                      const SetPropagation &propagation) {
    ZonotopeBatchOptions options;
    options.num_approx_err = propagation.num_approx_err;
    options.poly_method = propagation.poly_method;
    options.approx_error_order = propagation.approx_error_order;
    const ZonotopeBatch Y =
        propagation.custom_backward
            ? evaluate_zonotope_batch_custom(net, from_torch(c), from_torch(G), options,
                                             propagation.exact_backprop)
            : net.evaluate_zonotope_batch(from_torch(c), from_torch(G), options);
    return {to_torch(Y.c), to_torch(Y.G)};
}

NeuralNetwork cast_network(const NeuralNetwork &nn, const torch::TensorOptions &options) {
    if (!(nn.is_dense() && nn.is_chain()))
        CORA_FAIL(Error::not_supported, "the network of an agent must be dense layers in a chain");
    // the weights as torch tensors of the agent's dtype and device, whatever backend they are on
    const auto torch_weights = [&](const Tensor &t) {
        // NOLINTNEXTLINE(backend): a network built on another backend is moved to libtorch here
        if (is_torch(t)) return to_torch(t).detach().to(options);
        const std::vector<double> values = t.data();
        std::vector<int64_t> shape(t.shape().begin(), t.shape().end());
        return torch::from_blob(const_cast<double *>(values.data()), shape, torch::kFloat64)
            .clone()
            .to(options);
    };
    std::vector<NeuralNetwork::Layer> layers;
    for (const NeuralNetwork::Layer &layer : nn.layers())
        layers.push_back({from_torch(torch_weights(layer.W)), from_torch(torch_weights(layer.b))});
    return NeuralNetwork(layers, nn.activations());
}

double Noise::scale() const {
    if (!generators.defined()) return radius;
    // CORA's mean over the rows of the sum of the absolute generators
    return to_torch(generators).abs().sum(1).mean().item<double>();
}

torch::Tensor noise_generators(const Noise &noise, int64_t n, int64_t batch,
                               const torch::TensorOptions &options) {
    const torch::Tensor rows = noise.generators.defined()
                                   ? to_torch(noise.generators).t().to(options)
                                   : noise.radius * torch::eye(n, options);
    return rows.unsqueeze(0).expand({batch, rows.size(0), rows.size(1)}).contiguous();
}

torch::Tensor pad_generators(const torch::Tensor &G, int64_t q_total) {
    if (G.size(1) >= q_total) return G.slice(1, 0, q_total);
    return torch::cat({G, torch::zeros({G.size(0), q_total - G.size(1), G.size(2)}, G.options())},
                      1);
}

torch::Tensor volume_loss(const torch::Tensor &G) {
    // r (B, k): the radius; log(2 r) above 1e-30, else (a point set) 0 and no gradient
    const torch::Tensor r = G.abs().sum(1);
    const torch::Tensor positive = r > 1e-30; // NOLINT(tolerance): the radius of a point set
    const torch::Tensor safe = torch::where(positive, r, torch::ones_like(r));
    return (torch::log(2.0 * safe) * positive.to(r.scalar_type())).sum() / double(G.size(0));
}

torch::Tensor td_target(const torch::Tensor &reward, const torch::Tensor &terminated,
                        const torch::Tensor &q, double gamma) {
    // r + (1 - done) gamma q, with the rewards a column
    return reward.unsqueeze(1) + (1.0 - terminated.unsqueeze(1)) * gamma * q;
}

void soft_update(NeuralNetworkModule &target, const NeuralNetworkModule &source, double tau) {
    torch::NoGradGuard no_grad;
    const auto t = target->parameters(), s = source->parameters();
    for (std::size_t k = 0; k < t.size(); ++k) t[k].mul_(1.0 - tau).add_(s[k] * tau);
}

// The critic loss ---------------------------------------------------------------------------------

RlLoss critic_loss(const NeuralNetwork &critic, const Batch &batch, const torch::Tensor &target,
                   const Noise &noise, const CriticMethod &method) {
    const torch::Tensor input = torch::cat({batch.state, batch.action}, 1);
    const double B = double(batch.state.size(0));
    const auto *set = std::get_if<SetCritic>(&method);
    if (!set) {
        // the value at the points: half the squared error
        const torch::Tensor center = 0.5 / B * (target - aux_values(critic, input)).square().sum();
        return {center, center, aux_zeros_like_scalar(center)};
    }
    if (!batch.action_gens.defined())
        CORA_FAIL(Error::wrong_value,
                  "critic_loss: a set-based critic needs the generators of the actions "
                  "(Batch::action_gens)");
    // the state's noise ball and the action's set, over the same generators
    const int64_t q = batch.action_gens.size(1);
    const torch::Tensor G0 =
        noise_generators(noise, batch.state.size(1), batch.state.size(0), batch.state.options());
    const torch::Tensor G = torch::cat({pad_generators(G0, q), batch.action_gens}, 2);
    const SetValue Y = evaluate_set(critic, input, G, set->propagation);
    const torch::Tensor center = 0.5 / B * (target - Y.c).square().sum();
    const torch::Tensor vol = volume_loss(Y.G) / noise.scale();
    return {center + set->eta * vol, center, vol};
}

// The actor loss ----------------------------------------------------------------------------------

RlLoss actor_loss(const NeuralNetwork &actor, const NeuralNetwork &critic,
                  const torch::Tensor &state, const Noise &noise, const ActorMethod &actor_method,
                  const CriticMethod &critic_method) {
    const auto *set_actor = std::get_if<SetActor>(&actor_method);
    const auto *set_critic = std::get_if<SetCritic>(&critic_method);
    if (set_critic && !set_actor)
        CORA_FAIL(Error::wrong_field_value,
                  "actor_loss: a set-based critic needs a set-based actor (SetActor)");
    if (!set_actor) {
        // the points: minus the mean value of the action
        const torch::Tensor a = aux_values(actor, state);
        const torch::Tensor center = -aux_values(critic, torch::cat({state, a}, 1)).mean();
        return {center, center, aux_zeros_like_scalar(center)};
    }
    // the action set over the noise ball of the observations
    const double scale = noise.scale();
    const torch::Tensor G0 = noise_generators(noise, state.size(1), state.size(0), state.options());
    const SetValue A = evaluate_set(actor, state, G0, set_actor->propagation);
    const torch::Tensor vol_a = volume_loss(A.G);
    if (!set_critic) {
        const torch::Tensor center = -aux_values(critic, torch::cat({state, A.c}, 1)).mean();
        const torch::Tensor vol = vol_a / scale;
        return {center + set_actor->eta * vol, center, vol};
    }
    // the value set of the action set: its size enters with (1 - omega) eta / scale, the actor's
    // own with omega eta / scale: autograd differentiates this sum exactly (CORA's held lines have
    // no gradient of the size through the action's center; its exact_backprop weighs that part by
    // 1)
    const double s = (1.0 - set_actor->omega) * set_actor->eta / scale;
    const torch::Tensor G = torch::cat({pad_generators(G0, A.G.size(1)), A.G}, 2);
    const SetValue Q =
        evaluate_set(critic, torch::cat({state, A.c}, 1), G, set_critic->propagation);
    const torch::Tensor center = -Q.c.mean();
    const torch::Tensor total =
        center + s * volume_loss(Q.G) + set_actor->eta * set_actor->omega / scale * vol_a;
    return {total, center, vol_a / scale};
}

// The attacks -------------------------------------------------------------------------------------

torch::Tensor attack_observation(const AttackActor &attack, const Noise &noise,
                                 const torch::Tensor &observation, const NeuralNetwork &actor,
                                 const NeuralNetwork &critic, torch::Generator &generator) {
    torch::NoGradGuard no_grad;
    const int64_t N = observation.size(0), n = observation.size(1);
    const torch::Tensor G0 = noise_generators(noise, n, 1, observation.options()).squeeze(0);
    const auto uniform = [&](c10::IntArrayRef shape) {
        const torch::Tensor u =
            torch::rand(shape, generator, observation.options().device(torch::kCPU));
        return (2.0 * u - 1.0).to(observation.device());
    };
    // a point (rand) or a corner (extreme) of the ball
    if (attack.kind == AttackActor::Kind::rand)
        return observation + uniform({N, G0.size(0)}).matmul(G0);
    if (attack.kind == AttackActor::Kind::extreme)
        return observation + uniform({N, G0.size(0)}).sign().matmul(G0);
    // naive and grad: the samples that the critic values least, if below the value without attack
    const int64_t I = attack.samples;
    const torch::Tensor a_star = aux_values(actor, observation);
    const torch::Tensor q_star = aux_values(critic, torch::cat({observation, a_star}, 1));
    const double epsilon = noise.scale();
    const torch::Tensor b = aux_beta(attack, {N, I, n}, observation, generator);
    torch::Tensor samples;
    if (attack.kind == AttackActor::Kind::naive) {
        // symmetric around the observation: (2 b - 1) epsilon of the Beta sample b
        samples = observation.unsqueeze(1) + (2.0 * b - 1.0) * epsilon;
    } else {
        // against the gradient of the value with respect to the observation, normalized
        const torch::Tensor x = torch::cat({observation, a_star}, 1);
        const torch::Tensor grad =
            to_torch(critic.backprop(from_torch(x), from_torch(torch::ones_like(q_star))))
                .slice(1, 0, n);
        const torch::Tensor direction =
            grad / grad.norm(2, 1, true).clamp_min(std::numeric_limits<double>::min());
        samples = observation.unsqueeze(1) - b * direction.unsqueeze(1) * epsilon;
    }
    const torch::Tensor flat = samples.reshape({N * I, n});
    const torch::Tensor a = aux_values(actor, flat);
    const torch::Tensor q = aux_values(critic, torch::cat({flat, a}, 1)).reshape({N, I});
    const auto [q_min, index] = q.min(1);
    // the least valued sample of each observation
    const torch::Tensor chosen =
        samples.gather(1, index.view({N, 1, 1}).expand({N, 1, n})).squeeze(1);
    const torch::Tensor better = (q_min < q_star.squeeze(1)).unsqueeze(1);
    return torch::where(better, chosen, observation);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

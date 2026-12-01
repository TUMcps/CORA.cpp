// priv_actor - the actor of an agent
//
// See cora/nn/rl/actor.h. The step differentiates the loss with respect to the actor's own
// parameters only (autograd::grad), so that the critic that the loss passes through keeps its
// gradients clean, and then lets torch's optimizer step.
//
// Syntax:
//           RlLoss l = actor.train(critic, state, noise);
//
// See also: cora/nn/rl/actor.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@actor/actor.m
// CORA: nn/rl/@actor/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/actor.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Actor::Actor(const NeuralNetwork &nn, const ActorOptions &options,
             const torch::TensorOptions &tensor_options)
    : module_(cast_network(nn, tensor_options)), target_(cast_network(nn, tensor_options)),
      options_(options), optimizer_(make_optimizer(module_->parameters(), options.optim)) {
    module_->to(tensor_options.device());
    target_->to(tensor_options.device());
}

torch::Tensor Actor::act(const torch::Tensor &observation) const {
    // acting records no graph
    torch::NoGradGuard no_grad;
    return to_torch(network().evaluate(from_torch(observation)));
}

torch::Tensor Actor::act_target(const torch::Tensor &observation) const {
    torch::NoGradGuard no_grad;
    return to_torch(target_network().evaluate(from_torch(observation)));
}

bool Actor::bounded() const {
    return module_->network().activations().back() != Activation::identity;
}

int64_t Actor::action_generators(const Noise &noise) const {
    const auto *set = std::get_if<SetActor>(&options_.method);
    if (!set) return 0;
    // the generators of the output set of one observation over the noise ball
    torch::NoGradGuard no_grad;
    const torch::Tensor p = module_->parameters().front();
    const int64_t n = network().input_dim();
    const torch::Tensor c = torch::zeros({1, n}, p.options());
    return evaluate_set(network(), c, noise_generators(noise, n, 1, p.options()), set->propagation)
        .G.size(1);
}

RlLoss Actor::train(const Critic &critic, const torch::Tensor &state, const Noise &noise) {
    // the weights of the sizes of the sets, scaled by the ramp
    ActorMethod method = options_.method;
    if (auto *set = std::get_if<SetActor>(&method)) set->eta *= weight_scale_;
    const RlLoss loss =
        actor_loss(network(), critic.network(), state, noise, method, critic.options().method);
    // only the actor's parameters are differentiated
    const std::vector<torch::Tensor> params = module_->parameters();
    const std::vector<torch::Tensor> grads =
        torch::autograd::grad({loss.total}, params, {}, false, false, true);
    optimizer_->zero_grad(true);
    for (std::size_t k = 0; k < params.size(); ++k)
        params[k].mutable_grad() =
            grads[k].defined() ? grads[k].detach().clone() : torch::zeros_like(params[k]);
    optimizer_->step();
    return loss;
}

void Actor::update_target(double tau) { soft_update(target_, module_, tau); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

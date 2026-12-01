// priv_critic - the critic of an agent
//
// See cora/nn/rl/critic.h. The state and the action are one input (B, n + m).
//
// Syntax:
//           RlLoss l = critic.train(batch, target, noise);
//
// See also: cora/nn/rl/critic.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Manuel Wendl
// CORA: nn/rl/@critic/critic.m
// CORA: nn/rl/@critic/train.m
// CORA: nn/rl/@critic/getPolicyGradient.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/critic.h"

#include "cora/global/backend/torch.h"
#include "cora/global/error.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Critic::Critic(const NeuralNetwork &nn, const CriticOptions &options,
               const torch::TensorOptions &tensor_options)
    : module_(cast_network(nn, tensor_options)), target_(cast_network(nn, tensor_options)),
      options_(options), optimizer_(make_optimizer(module_->parameters(), options.optim)) {
    module_->to(tensor_options.device());
    target_->to(tensor_options.device());
}

torch::Tensor Critic::value(const torch::Tensor &state, const torch::Tensor &action) const {
    // acting records no graph
    torch::NoGradGuard no_grad;
    return to_torch(network().evaluate(from_torch(torch::cat({state, action}, 1))));
}

torch::Tensor Critic::value_target(const torch::Tensor &state, const torch::Tensor &action) const {
    torch::NoGradGuard no_grad;
    return to_torch(target_network().evaluate(from_torch(torch::cat({state, action}, 1))));
}

RlLoss Critic::train(const Batch &batch, const torch::Tensor &target, const Noise &noise) {
    // the weight of the size of the value set, scaled by the ramp
    CriticMethod method = options_.method;
    if (auto *set = std::get_if<SetCritic>(&method)) set->eta *= weight_scale_;
    const RlLoss loss = critic_loss(network(), batch, target, noise, method);
    optimizer_->zero_grad();
    loss.total.backward();
    optimizer_->step();
    return loss;
}

void Critic::update_target(double tau) { soft_update(target_, module_, tau); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// priv_optimizer - torch's SGD and Adam from the optimizer options, and the clipping of gradients
//
// SGD (lr, momentum, lambda) is torch::optim::SGD with momentum and weight_decay, Adam (lr, beta1,
// beta2, epsilon, lambda, amsgrad) is torch::optim::Adam: the moment estimates, the bias correction
// folded into the step size and sqrt(vt) / sqrt(1 - beta2^t) + epsilon are torch's formulas, and
// the weight decay is the L2 term lambda w added to the gradient in both. The reference SGD keeps
// v = momentum v - lr g with the learning rate of each step in it, torch's the buffer
// m = momentum m + g: the same while the learning rate is constant.
//
// Syntax:
//           auto optimizer = make_optimizer(parameters, OptimizerOptions::sgd(0.01, 0.9));
//
// See also: cora/nn/train/optimizer.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/optim/nnOptimizer.m:step
// CORA: nn/optim/nnOptimizer.m:deleteGrad
// CORA: nn/optim/nnSGDOptimizer.m:nnSGDOptimizer
// CORA: nn/optim/nnAdamOptimizer.m:nnAdamOptimizer

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/optimizer.h"
#include "cora/nn/train/options/optimizer_options.h"

#include <memory>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

std::unique_ptr<torch::optim::Optimizer>
make_optimizer(const std::vector<torch::Tensor> &parameters, const OptimizerOptions &options) {
    // 1. the options checked
    options.validate();
    // 2. SGD, if the options ask for it
    if (options.kind == OptimizerOptions::Kind::sgd) {
        return std::make_unique<torch::optim::SGD>(parameters, torch::optim::SGDOptions(options.lr)
                                                                   .momentum(options.momentum)
                                                                   .weight_decay(options.lambda));
    }
    // 3. Adam otherwise
    return std::make_unique<torch::optim::Adam>(parameters,
                                                torch::optim::AdamOptions(options.lr)
                                                    .betas({options.beta1, options.beta2})
                                                    .eps(options.epsilon)
                                                    .weight_decay(options.lambda)
                                                    .amsgrad(options.amsgrad));
}

void clip_grad_norm(const std::vector<torch::Tensor> &parameters, double max_norm) {
    // 1. the norms of the gradients are not recorded
    torch::NoGradGuard no_grad;
    std::vector<torch::Tensor> norms;
    // 2. the norm of each gradient
    for (const torch::Tensor &p : parameters) {
        if (p.grad().defined()) {
            norms.push_back(p.grad().norm());
        }
    }
    // 3. nothing to clip where no parameter has a gradient
    if (norms.empty()) {
        return;
    }
    // 4. the global norm of the gradients
    const torch::Tensor total = torch::stack(norms).norm();
    // 5. torch's clip_grad_norm_ on the device: max_norm / (norm + 1e-6) where that is < 1
    const torch::Tensor scale =
        ((total + 1e-6) // NOLINT(tolerance): torch's clip_grad_norm_ constant
             .reciprocal() *
         max_norm)
            .clamp_max(1.0);
    // 6. the gradients scaled by it
    for (const torch::Tensor &p : parameters) {
        if (p.grad().defined()) {
            p.mutable_grad().mul_(scale);
        }
    }
}

void scale_lr(torch::optim::Optimizer &optimizer, double factor) {
    // 1. the learning rate of every group scaled, by the kind of its options
    for (auto &group : optimizer.param_groups()) {
        auto &options = group.options();
        if (auto *sgd = dynamic_cast<torch::optim::SGDOptions *>(&options)) {
            sgd->lr(sgd->lr() * factor);
        }
        // the options of Adam, as torch has them
        else if (auto *adam = dynamic_cast<torch::optim::AdamOptions *>(&options)) {
            adam->lr(adam->lr() * factor);
        } else if (auto *adamw = dynamic_cast<torch::optim::AdamWOptions *>(&options)) {
            adamw->lr(adamw->lr() * factor);
        }
    }
}

double current_lr(const torch::optim::Optimizer &optimizer) {
    // 1. the options of the first group
    const torch::optim::OptimizerOptions &options = optimizer.param_groups().front().options();
    // 2. SGD
    if (const auto *sgd = dynamic_cast<const torch::optim::SGDOptions *>(&options)) {
        return sgd->lr();
    }
    // 3. Adam
    if (const auto *adam = dynamic_cast<const torch::optim::AdamOptions *>(&options)) {
        return adam->lr();
    }
    // 4. AdamW
    if (const auto *adamw = dynamic_cast<const torch::optim::AdamWOptions *>(&options)) {
        return adamw->lr();
    }
    // 5. any other kind has none
    return 0.0;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

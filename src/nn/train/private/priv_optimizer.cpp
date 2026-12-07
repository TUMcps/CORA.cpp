// priv_optimizer - torch's SGD and Adam from CORA's options, and the clipping of gradients
//
// CORA's nnSGDOptimizer(lr, momentum, lambda) is torch::optim::SGD with momentum and weight_decay,
// nnAdamOptimizer(lr, beta1, beta2, epsilon, lambda, amsgrad) is torch::optim::Adam: CORA's moment
// estimates, bias correction folded into the step size and sqrt(vt) / sqrt(1 - beta2^t) + epsilon
// are torch's formulas, and the weight decay is the L2 term lambda w added to the gradient in both.
// CORA's SGD keeps v = momentum v - lr g with the learning rate of each step in it, torch's the
// buffer m = momentum m + g: the same while the learning rate is constant.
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
#include "cora/nn/train/options.h"

#include <memory>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

std::unique_ptr<torch::optim::Optimizer>
make_optimizer(const std::vector<torch::Tensor> &parameters, const OptimizerOptions &options) {
    options.validate();
    if (options.kind == OptimizerOptions::Kind::sgd) {
        return std::make_unique<torch::optim::SGD>(parameters, torch::optim::SGDOptions(options.lr)
                                                                   .momentum(options.momentum)
                                                                   .weight_decay(options.lambda));
    }
    return std::make_unique<torch::optim::Adam>(parameters,
                                                torch::optim::AdamOptions(options.lr)
                                                    .betas({options.beta1, options.beta2})
                                                    .eps(options.epsilon)
                                                    .weight_decay(options.lambda)
                                                    .amsgrad(options.amsgrad));
}

void clip_grad_norm(const std::vector<torch::Tensor> &parameters, double max_norm) {
    // the global norm of the gradients
    torch::NoGradGuard no_grad;
    std::vector<torch::Tensor> norms;
    for (const torch::Tensor &p : parameters) {
        if (p.grad().defined()) {
            norms.push_back(p.grad().norm());
        }
    }
    if (norms.empty()) {
        return;
    }
    // torch's clip_grad_norm_ on the device: scale by max_norm / (norm + 1e-6) where that is < 1
    const torch::Tensor total = torch::stack(norms).norm();
    const torch::Tensor scale =
        ((total + 1e-6) // NOLINT(tolerance): torch's clip_grad_norm_ constant
             .reciprocal() *
         max_norm)
            .clamp_max(1.0);
    for (const torch::Tensor &p : parameters) {
        if (p.grad().defined()) {
            p.mutable_grad().mul_(scale);
        }
    }
}

void scale_lr(torch::optim::Optimizer &optimizer, double factor) {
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
    const torch::optim::OptimizerOptions &options = optimizer.param_groups().front().options();
    if (const auto *sgd = dynamic_cast<const torch::optim::SGDOptions *>(&options)) {
        return sgd->lr();
    }
    if (const auto *adam = dynamic_cast<const torch::optim::AdamOptions *>(&options)) {
        return adam->lr();
    }
    if (const auto *adamw = dynamic_cast<const torch::optim::AdamWOptions *>(&options)) {
        return adamw->lr();
    }
    return 0.0;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// optimizer - torch's SGD and Adam from the optimizer options, and the clipping of gradients
//
// make_optimizer builds torch::optim::SGD or Adam on the parameters from OptimizerOptions: the
// momentum, the betas, epsilon and amsgrad map to torch's, the weight decay lambda to torch's
// coupled L2 weight_decay (added to the gradient; Adam's, not AdamW's decoupled decay).
// clip_grad_norm scales all gradients together by max_norm / (norm + 1e-6) where that is below 1,
// on the device, without a host round trip. scale_lr multiplies the learning rate of every group of
// an SGD or Adam optimizer. An actor or critic of reinforcement learning builds its optimizers
// here.
//
// Syntax:
//           opt = make_optimizer(parameters, options);
//           clip_grad_norm(parameters, max_norm);
//           scale_lr(optimizer, factor);
//           lr = current_lr(optimizer);
//
// Inputs:
//           parameters - the parameters to optimize, torch tensors with gradients
//           options - the kind (SGD or Adam), the learning rate and the weight decay, see
//             OptimizerOptions
//           max_norm - the largest joint L2 norm of the gradients
//           optimizer - a torch optimizer
//           factor - the factor of the learning rate
//
// Outputs:
//           opt - the torch optimizer over the parameters
//           lr - the learning rate of the first group (0 for another kind of optimizer)
//
// See also: cora/nn/train/options.h, cora/nn/train/trainer.h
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

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/options/optimizer_options.h"

#include <torch/torch.h>

#include <memory>
#include <vector>

namespace cora::nn {

/// torch's optimizer of the options over the parameters.
std::unique_ptr<torch::optim::Optimizer>
make_optimizer(const std::vector<torch::Tensor> &parameters, const OptimizerOptions &options);

/// Scales the gradients so that their joint L2 norm is at most max_norm (the norm of all parameters
/// together, as torch's clip_grad_norm_).
void clip_grad_norm(const std::vector<torch::Tensor> &parameters, double max_norm);

/// Multiplies the learning rate of every group by `factor`.
void scale_lr(torch::optim::Optimizer &optimizer, double factor);

/// The learning rate of the first group.
double current_lr(const torch::optim::Optimizer &optimizer);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

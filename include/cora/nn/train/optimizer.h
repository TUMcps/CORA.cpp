// optimizer - torch's SGD and Adam from CORA's optimizer options, and the clipping of gradients
//
// make_optimizer builds torch::optim::SGD or Adam on the parameters with the options of CORA's
// nnSGDOptimizer and nnAdamOptimizer: the momentum, the betas, epsilon and amsgrad map to torch's,
// the weight decay lambda to torch's coupled L2 weight_decay (added to the gradient, as CORA does;
// Adam's, not AdamW's decoupled decay). Decay of the learning rate is torch's scheduling (see
// fit); clip_grad_norm clips all gradients together as torch's utility does, on the device, without
// a host round trip. An actor or critic of reinforcement learning builds its optimizers here.
//
// Syntax:
//           auto optimizer = make_optimizer(model->parameters(), OptimizerOptions::adam(1e-3));
//           clip_grad_norm(model->parameters(), 1.0);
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

#include "cora/nn/train/options.h"

#include <torch/torch.h>

#include <memory>
#include <vector>

namespace cora::nn {

/// torch's optimizer of the options over the parameters.
std::unique_ptr<torch::optim::Optimizer>
make_optimizer(const std::vector<torch::Tensor> &parameters, const OptimizerOptions &options);

/// Scales the gradients so that their joint L2 norm is at most max_norm (CORA's gradThreshold, but
/// of all parameters together as torch's clip_grad_norm_).
void clip_grad_norm(const std::vector<torch::Tensor> &parameters, double max_norm);

/// Multiplies the learning rate of every group by `factor`.
void scale_lr(torch::optim::Optimizer &optimizer, double factor);

/// The learning rate of the first group.
double current_lr(const torch::optim::Optimizer &optimizer);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

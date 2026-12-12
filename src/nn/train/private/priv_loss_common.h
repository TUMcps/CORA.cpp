// priv_loss_common - what the losses share: outputs, the objective, the input interval
//
// The network's outputs on torch tensors, the objective on them, the noise ball cut to the input
// space, uniform random values from a seeded CPU generator (the same values on every device),
// CORA's computePGDAttack (sign steps of the cross-entropy's gradient, projected on the ball), the
// worst-case logits of an output interval (t .* lower + (1 - t) .* upper), and the propagations
// with autograd's or CORA's backward pass. TorchLoss is the base of the losses: the objective, the
// validation loss, the noise's progress and the seeded generator.
//
// Syntax:
//           torch::Tensor z = priv_pgd_attack(net, z0, t, epsilon, pgd, l, u);
//
// See also: cora/nn/train/loss.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/computePGDAttack.m
// CORA: nn/@neuralNetwork/train.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/backend/torch.h" // IWYU pragma: keep
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"
#include "cora/nn/train/custom_backward.h" // IWYU pragma: keep
#include "cora/nn/train/loss.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/perturbation.h"
#include "cora/nn/train/options/pgd.h"

#include <cstdint>
#include <utility>

namespace cora::nn {

/// The outputs (B, out) of the network at the rows x (B, in).
torch::Tensor priv_outputs(const NeuralNetwork &net, const torch::Tensor &x);

/// The objective of the outputs y at the targets t: a scalar.
torch::Tensor priv_objective(const Objective &objective, const torch::Tensor &t,
                             const torch::Tensor &y);

/// The input space's bounds as tensors like x (broadcast over the rows); default [0, 1] as host
/// scalars (the operations with x take them as numbers).
std::pair<torch::Tensor, torch::Tensor> priv_input_space(const Perturbation &p,
                                                         const torch::Tensor &x);

/// The interval [x - radius, x + radius] cut to the input space.
std::pair<torch::Tensor, torch::Tensor> priv_input_box(const Perturbation &p,
                                                       const torch::Tensor &x, double radius);

/// Uniform values in [0, 1) of the shape and type of x, from the generator, on x's device.
torch::Tensor priv_uniform_like(torch::Generator &generator, const torch::Tensor &x);

/// CORA's computePGDAttack from z0: `pgd.iterations` steps of the cross-entropy's gradient sign,
/// each projected on [max(l, z0 - epsilon), min(u, z0 + epsilon)]; records no gradient.
torch::Tensor priv_pgd_attack(const NeuralNetwork &net, const torch::Tensor &z0,
                              const torch::Tensor &t, double epsilon, const Pgd &pgd,
                              const torch::Tensor &l, const torch::Tensor &u);

/// The output interval of the interval propagation: autograd's, or CORA's backward pass if
/// `custom`.
std::pair<torch::Tensor, torch::Tensor> priv_interval(const NeuralNetwork &net, bool custom,
                                                      const torch::Tensor &l,
                                                      const torch::Tensor &u);

/// The output set of the zonotope propagation: autograd's, or CORA's backward pass if `custom`.
struct SetOutput {
    torch::Tensor c, G, dr; ///< dr is undefined when every error has a generator
};
SetOutput priv_zonotope(const NeuralNetwork &net, bool custom, bool exact, const torch::Tensor &c,
                        const torch::Tensor &G, const ZonotopeBatchOptions &options);

/// The worst-case logits of the output interval: the lower bound at the target, the upper at the
/// rest.
torch::Tensor priv_worst_case(const torch::Tensor &t, const torch::Tensor &lower,
                              const torch::Tensor &upper);

/// A loss value of torch scalars.
LossValue priv_value(const torch::Tensor &total, const torch::Tensor &center,
                     const torch::Tensor &vol);

/// The loss of the outputs at the points (the objective), as a LossValue.
LossValue priv_point_value(const Objective &objective, const NeuralNetwork &net, const Tensor &x,
                           const Tensor &t);

/// The base of the losses: the objective, the noise's progress and a seeded generator.
class TorchLoss : public Loss {
  public:
    TorchLoss(Objective objective, uint64_t seed);
    Tensor at_points(const NeuralNetwork &net, const Tensor &x, const Tensor &t) const override;
    void set_progress(double scale) override { scale_ = scale; }

  protected:
    Objective objective_;
    double scale_ = 1.0;
    torch::Generator generator_;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

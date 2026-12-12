// loss - a training method as a composable loss over a batch
//
// A Loss is a function of a network (its weights torch tensors with gradients), a batch of inputs x
// (B, in) and targets t (B, out), built from the propagations of the network: points (PointLoss),
// the output zonotopes of noise balls (SetLoss), PGD attacks (MadryLoss, TradesLoss), interval
// bounds (GowalLoss, SabrLoss). It returns scalars with their autograd graph, so that a program can
// use it in its own loop: `net = module->network();  v = (*loss)(net, x, t);  v.total.backward();
// step`. train() and fit() are conveniences on top. The robust losses have a noise that the trainer
// ramps up through set_progress; at noise 0 each is the point loss, as in CORA. The same loss is
// the validation loss, evaluated at points. An actor or critic of reinforcement learning composes
// them.
//
// Syntax:
//           auto loss = make_loss(SetOptions{...});
//           LossValue v = (*loss)(net, x, t);
//
// Inputs:
//           net - a dense chain on the torch backend, x, t - rows on the network's device
//
// Outputs:
//           v.total - the loss to minimize, v.center - the loss of the center, v.vol - the size
//
// See also: cora/nn/train/options.h, cora/nn/train/trainer.h, cora/nn/train/custom_backward.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.
//    [2] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, A. Vladu. "Towards deep learning models
//        resistant to adversarial attacks", ICLR 2018.
//    [3] S. Gowal et al. "Scalable verified training for provably robust image classification",
//        ICCV 2019.
//    [4] M. N. Mueller, F. Eckert, M. Fischer, M. Vechev. "Certified training: small boxes are all
//        you need", ICLR 2023.
//    [5] H. Zhang, Y. Yu, J. Jiao, E. Xing, L. El Ghaoui, M. Jordan. "Theoretically principled
//        trade-off between robustness and accuracy", ICML 2019.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/train/options/method_options.h"

#include <memory>

namespace cora::nn {

/// The scalars of a batch's loss, with their autograd graph (center and vol for the records).
struct LossValue {
    /// The total loss.
    Tensor total;
    /// The loss of the center.
    Tensor center;
    /// The loss of the volume.
    Tensor vol;
};

/// A training method as a composable loss over a batch.
class Loss {
  public:
    /// Deletes a loss through a pointer to the base.
    virtual ~Loss() = default;
    /// The loss of the batch (x, t) of the network.
    virtual LossValue operator()(const NeuralNetwork &net, const Tensor &x, const Tensor &t) = 0;
    /// The loss at points (the validation loss): the objective of the method on the outputs.
    virtual Tensor at_points(const NeuralNetwork &net, const Tensor &x, const Tensor &t) const = 0;
    /// The progress of the noise's ramp-up in [0, 1] (kappa of gowal ramps down with it).
    virtual void set_progress(double scale) { (void)scale; }
};

/// The loss of the options, e.g. make_loss(SetOptions{...}); the options are validated.
std::unique_ptr<Loss> make_loss(const MethodOptions &options);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

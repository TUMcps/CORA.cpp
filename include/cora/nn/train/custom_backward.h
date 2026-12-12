// custom_backward - set propagations with manual backward passes, differentiable in the weights
//
// A custom autograd function per propagation: the forward pass is the network's own
// (evaluate_zonotope_batch, evaluate_interval_batch), the backward pass is the manual one of
// backprop_zonotope_batch (with exact: through the bounds of the lines, else the lines are held;
// the weights' gradient is the sum over the batch of the center's term g_c c^T and the generators'
// term g_G G^T) and of backprop_interval_batch. The result is differentiable in the inputs and in
// the weights of the network (its W and b are torch leaves with gradients). The gradients of the
// radius dr (if any), the centers and the generators flow back to c, G, W and b. Autograd's
// gradients through the plain propagations are the default of training; these are the option
// (TrainOptions::custom_backward) to use the manual passes. Raises Error::not_supported if the
// network is not a dense chain.
//
// Syntax:
//           Y = evaluate_zonotope_batch_custom(nn, c, G);
//           Y = evaluate_zonotope_batch_custom(nn, c, G, options);
//           Y = evaluate_zonotope_batch_custom(nn, c, G, options, exact);
//           [yl, yu] = evaluate_interval_batch_custom(nn, l, u);
//
// Inputs:
//           nn - a dense chain whose weights are torch tensors with gradients
//           c - centers of the input zonotopes (B, n)
//           G - generators of the input zonotopes (B, q, n)
//           l - lower ends of the input intervals (B, n)
//           u - upper ends of the input intervals (B, n)
//           options - the options of evaluate_zonotope_batch (default ZonotopeBatchOptions())
//           exact - whether the gradient goes through the bounds of the lines (default true)
//
// Outputs:
//           Y - the output zonotopes: centers c (B, m), generators G (B, q + errors, m), radius dr
//             (B, m)
//           yl - lower ends of the output intervals (B, m)
//           yu - upper ends of the output intervals (B, m)
//
// See also: cora/nn/train/options.h, cora/nn/neural_network/neural_network.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Set-based training for neural network verification",
//        Transactions on Machine Learning Research, 2025.
//    [2] S. Gowal et al. "Scalable verified training for provably robust image classification",
//        ICCV 2019.

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/backpropZonotopeBatch.m
// CORA: nn/@neuralNetwork/backpropIntervalBatch.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/zonotope_batch_options.h"

#include <utility>

namespace cora::nn {

/// evaluate_zonotope_batch with the backward pass of backprop_zonotope_batch (exact: through the
/// lines' bounds). The gradients of dr (if any) and of the centers and
/// generators go back to c, G and the weights.
ZonotopeBatch evaluate_zonotope_batch_custom(const NeuralNetwork &nn, const Tensor &c,
                                             const Tensor &G,
                                             const ZonotopeBatchOptions &options = {},
                                             bool exact = true);

/// evaluate_interval_batch with the backward pass of backprop_interval_batch.
std::pair<Tensor, Tensor> evaluate_interval_batch_custom(const NeuralNetwork &nn, const Tensor &l,
                                                         const Tensor &u);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

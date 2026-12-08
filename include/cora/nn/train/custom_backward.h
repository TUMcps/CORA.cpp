// custom_backward - the set propagations with CORA's hand-written backward passes
//
// A custom autograd function per propagation: the forward pass is the network's own (evaluate_
// zonotope_batch, evaluate_interval_batch), the backward pass is CORA's manual one, including the
// gradients in the weights that CORA's layers accumulate: backpropZonotopeBatch (with its
// exact_backprop setting, 'sum' weight update) and backpropIntervalBatch. The result is
// differentiable in the inputs and in the weights of the network (its W and b are torch leaves with
// gradients), as with LinearSys' custom_backward for the matrix exponential. Dense chains only.
// Autograd's gradients through the plain propagations are the default of training; these are the
// option (TrainOptions::custom_backward) to reproduce CORA's.
//
// Syntax:
//           ZonotopeBatch Y = evaluate_zonotope_batch_custom(nn, c, G, options, exact);
//           auto [yl, yu] = evaluate_interval_batch_custom(nn, l, u);
//
// Inputs:
//           nn - a dense chain whose weights are torch tensors, c, G - (B, n), (B, q, n),
//           l, u - (B, n), options - ZonotopeBatchOptions, exact - CORA's exact_backprop
//
// Outputs:
//           Y - the output sets (B, m), (B, q + errors, m), radius dr; yl, yu - (B, m)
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

#include <utility>

namespace cora::nn {

/// evaluate_zonotope_batch with the backward pass of CORA's backpropZonotopeBatch (exact: through
/// the lines' bounds, CORA's exact_backprop). The gradients of dr (if any) and of the centers and
/// generators go back to c, G and the weights.
ZonotopeBatch evaluate_zonotope_batch_custom(const NeuralNetwork &nn, const Tensor &c,
                                             const Tensor &G,
                                             const ZonotopeBatchOptions &options = {},
                                             bool exact = true);

/// evaluate_interval_batch with the backward pass of CORA's backpropIntervalBatch.
std::pair<Tensor, Tensor> evaluate_interval_batch_custom(const NeuralNetwork &nn, const Tensor &l,
                                                         const Tensor &u);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

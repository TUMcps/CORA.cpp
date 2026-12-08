// module - a network as a torch module: parameters, devices, dtypes and state_dict
//
// NeuralNetworkModule holds the weights W_k and biases b_k of a dense chain as the parameters of a
// torch::nn::Module (named W0, b0, W1, ...), so that parameters(), to(device), to(dtype), train(),
// torch::save and torch::load, torch's optimizers and schedulers work on it. network() is the
// NeuralNetwork on the current parameters, with their autograd graph (what a loss reads); trained()
// is a copy detached from them (the NeuralNetwork a training returns). Raises Error::not_supported
// if the network is not a dense chain.
//
// Syntax:
//           NeuralNetworkModule model(nn);
//           model->to(torch::kCUDA);
//           torch::optim::Adam opt(model->parameters(), 1e-3);
//           NeuralNetwork net = model->network();
//           NeuralNetwork done = model->trained();
//           NeuralNetwork done = model->trained(device);
//           torch::Tensor y = model->forward(x);
//
// Inputs:
//           nn - a dense chain on the torch backend; its weights are copied
//           device - where the copy lives, "cpu", "cuda", ... (default: where the parameters are)
//           x - the points (B, in)
//
// Outputs:
//           model - the module with the parameters W0, b0, W1, ...
//           net - the network on the parameters now, differentiable in them
//           done - the network of the parameters' values, detached
//           y - the outputs of the network at x (B, out)
//
// See also: cora/nn/train/loss.h, cora/nn/train/trainer.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/castWeights.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/neural_network.h"

#include <string>
#include <torch/torch.h>
#include <vector>

namespace cora::nn {

/// A network as a torch module: parameters, devices, dtypes and state_dict.
class NeuralNetworkModuleImpl : public torch::nn::Module {
  public:
    /// The module of a dense chain on the torch backend: its weights are copied.
    explicit NeuralNetworkModuleImpl(const NeuralNetwork &nn);
    /// The outputs at the rows x (B, in).
    torch::Tensor forward(const torch::Tensor &x);
    /// The network on the parameters now (differentiable in them).
    NeuralNetwork network() const;
    /// The network of the parameters' values, detached, on `device` (empty: where they are).
    NeuralNetwork trained(const std::string &device = "") const;

  private:
    NeuralNetwork structure_;
    std::vector<torch::Tensor> params_;
};

/// The module of a network, as a torch module holder.
TORCH_MODULE(NeuralNetworkModule);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //

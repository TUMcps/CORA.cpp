// torch - the libtorch backend of Tensor: batched tensors on the CPU or a CUDA device
//
// Differentiable through autograd. Only built with libtorch. TensorFloat-32 in float32 products
// and convolutions on CUDA (cuBLAS, cuDNN) is a switch of the process's libtorch: the first torch
// backend or wrapped tensor (from_torch) turns it off, and a torch backend made later sets it to
// its option tf32 (spec ",tf32"), so an attack's float32 point holds in ONNX Runtime.
//
// Syntax:
//           BackendScope scope("torch");
//           Tensor t = from_torch(x);
//           torch::Tensor x = to_torch(t);
//
// See also: tensor.h, eigen.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"

#include <memory>
#include <string>
#include <torch/torch.h>

namespace cora {

/// The libtorch backend on `device`, for `backend(spec)` and `BackendScope`. `custom_backward`
/// differentiates the matrix exponential with a hand-written backward pass, not autograd's own.
/// `tf32` allows TensorFloat-32 on CUDA (the process's switch, see above).
std::shared_ptr<const Tensor::Backend> torch_backend(const torch::Device &device,
                                                     bool custom_backward, bool tf32 = false);

/// The libtorch backend of a spec after the name, "torch[:device][,option]...": the device is "cpu"
/// (default), "cuda", "cuda:<i>" or another that libtorch has, the options are `custom_backward`
/// and `tf32` (see above); anything else is an error.
std::shared_ptr<const Tensor::Backend> torch_backend(const BackendSpec &spec);

/// What the torch backend says about itself in the list of backends.
BackendDoc torch_doc();

/// Whether libtorch allows TensorFloat-32 in float32 products on CUDA (the last torch backend's).
bool torch_tf32();

/// Sets libtorch's intra-op pool to `n` threads, and its inter-op pool too the first time
/// (libtorch allows that once, before any parallel work).
void torch_set_threads(int n);

/// The device named "cpu", "gpu" (CUDA), "cuda" or "cuda:<index>"; anything else is an error.
torch::Device torch_device(const std::string &name);

/// Wraps an existing tensor; `custom_backward` carries over to every tensor made from it.
Tensor from_torch(const torch::Tensor &t, bool custom_backward = false);

/// The tensor inside one made by `from_torch`, or by an operation on one.
torch::Tensor to_torch(const Tensor &t);

/// Whether the tensor belongs to the libtorch backend.
bool is_torch(const Tensor &t);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

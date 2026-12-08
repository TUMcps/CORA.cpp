// eigen - the Eigen backend of Tensor: float64 or float32 tensors of any shape on the CPU
//
// Syntax:
//           BackendScope scope("eigen");
//           Tensor t = from_eigen(m);
//           Eigen::MatrixXd m = to_eigen(t);
//
// See also: tensor.h, host.h, torch.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"

#include <Eigen/Dense>
#include <memory>

namespace cora {

/// The Eigen backend of a spec after the name, for `backend(spec)` and `BackendScope`; Eigen has
/// neither device nor options, so a spec with either is an error.
std::shared_ptr<const Tensor::Backend> eigen_backend(const BackendSpec &spec = {});

/// What the Eigen backend says about itself in the list of backends.
BackendDoc eigen_doc();

/// A copy of an Eigen matrix as a tensor.
Tensor from_eigen(const Eigen::MatrixXd &m);

/// A copy of a float64 matrix (n, m) of a host backend as an Eigen matrix.
Eigen::MatrixXd to_eigen(const Tensor &t);

/// Whether the tensor belongs to the Eigen backend.
bool is_eigen(const Tensor &t);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

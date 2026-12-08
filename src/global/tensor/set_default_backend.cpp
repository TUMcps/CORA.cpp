// set_default_backend - the backend for new tensors of threads without a BackendScope
//
// New tensors made from numbers (Tensor({{1, 2}}), Tensor::zeros) use it; existing tensors keep
// their own backend, and a tensor made like another follows that one. Initially it is
// $CORACPP_BACKEND, else "eigen". An unknown spec raises Error::wrong_value. The store is atomic:
// threads may call it.
//
// Syntax:
//           set_default_backend(spec);
//
// Inputs:
//           spec - the backend, as backend() takes it:
//             "eigen" (default)   the Eigen library on the CPU
//             "lean"              the reference backend of the CORALean oracle
//             "torch"             libtorch on the CPU, in a build with libtorch
//             "torch:cuda"        libtorch on CUDA device 0, "torch:cuda:<i>" device i
//
// See also: backend, BackendScope

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_default.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

void set_default_backend(const std::string &spec) {
    // 1. the backend of the spec is the default
    priv_default().store(&backend(spec), std::memory_order_release);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

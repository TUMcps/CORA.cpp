// backend - the backend of a name, the backend of this thread, and the process default
//
// A backend makes the tensors of one library from host numbers. Its string is
// name[:device][,option]...: "eigen", "lean", with libtorch "torch", or a registered name; the
// backend reads what follows the name (torch: "cpu", "cuda", "cuda:1"; ",custom_backward" for the
// hand-written backward of expm, ",tf32" for TensorFloat-32 on CUDA). The same string returns the
// same object. Without an argument, the backend of this thread's innermost BackendScope applies,
// else set_default_backend, initially $CORACPP_BACKEND, else "eigen". Certificates come with
// "lean" only: there a proven operation is bit for bit the algorithm proven sound (float64, round
// to nearest), so the certificate holds up to rounding errors. The others run the same algorithm,
// agree with "lean" only within a tolerance and trust their solvers' own tolerance: for a
// certified result, use "lean".
//
// Syntax:
//           chosen = backend(backend);
//           chosen = backend();
//
// Inputs:
//           backend - the backend of a registered name; an unknown name, option or device raises
//             Error::wrong_value
//             "eigen" (default)   the Eigen library on the CPU, no device or option (not certified)
//             "lean"              the certified reference: float64 on the CPU, the oracle's order
//             "torch"             libtorch on the CPU, in a build with libtorch (not certified)
//             "torch:cuda"        libtorch on CUDA device 0; "torch:cuda:<i>" device i
//
// Outputs:
//           chosen - the backend that makes tensors from host numbers
//
// See also: register_backend, set_default_backend, BackendScope, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_backend_registry.h"
#include "global/tensor/private/priv_default.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <string>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The backend that CORACPP_BACKEND names, else eigen.
const Tensor::Backend &aux_chosen_backend() {
    const char *env = std::getenv("CORACPP_BACKEND");
    const std::string name = env && *env ? env : "eigen";
    return backend(name);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Backends ----------------------------------------------------------------------------------------

// The backend `backend`, made once and kept for the program: a scope then holds a plain pointer.
const Tensor::Backend &backend(const std::string &backend) {
    // 1. the registry makes the backend with its factory, once
    return priv_backend(backend);
}


// Default -----------------------------------------------------------------------------------------

// This thread's backend: a scope's, else the process default ($CORACPP_BACKEND, else eigen).
const Tensor::Backend &backend() {
    // 1. the backend of the scope, if any
    if (priv_scoped) {
        return *priv_scoped;
    }
    // 2. the default, if chosen
    const Tensor::Backend *current = priv_default().load(std::memory_order_acquire);
    // 3. result
    if (current) {
        return *current;
    }
    // 4. the first call chooses it: by the environment, else eigen
    const Tensor::Backend &chosen = aux_chosen_backend();
    // 5. the first thread to get here sets the default; another may have chosen the same meanwhile
    const Tensor::Backend *expected = nullptr;
    // 6. keep ours if the default is still unset
    priv_default().compare_exchange_strong(expected, &chosen, std::memory_order_acq_rel);
    // 7. the default, whoever set it
    return *priv_default().load(std::memory_order_acquire);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

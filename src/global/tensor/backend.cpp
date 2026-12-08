// backend - the backend of a spec, the backend of this thread, and the process default
//
// A backend makes the tensors of one library from host numbers. A spec is name[:device][,option]...
// with the names "eigen", "lean" and, in a build with libtorch, "torch"; the torch device is "cpu"
// (default), "cuda" or "cuda:1". The same spec returns the same backend object, made on first use.
// Without a spec, the backend of the innermost BackendScope of this thread applies, else the
// process default: set_default_backend, initially $CORACPP_BACKEND, else "eigen". A torch spec may
// end in ",custom_backward" (the hand-written backward of expm) or ",tf32" (TensorFloat-32 products
// on CUDA).
//
// Syntax:
//           chosen = backend(spec);
//           chosen = backend();
//
// Inputs:
//           spec - the backend; an unknown name, option or device raises Error::wrong_value:
//             "eigen" (default)   the Eigen library on the CPU, no device or option
//             "lean"              the reference backend, float64 on the CPU, in the oracle's order
//             "torch"             libtorch on the CPU, only in a build with libtorch
//             "torch:cuda"        libtorch on CUDA device 0; "torch:cuda:<i>" device i
//
// Outputs:
//           chosen - the backend that makes tensors from host numbers
//
// See also: set_default_backend, BackendScope, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_default.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The backend named by spec: "eigen", "torch", "torch:cuda", "torch:cuda:1", each with optional
/// ",custom_backward" and ",tf32" (libtorch only).
std::shared_ptr<const Tensor::Backend> aux_make_backend(const std::string &spec) {
    // spec is name[:device][,option]...
    const std::size_t comma = spec.find(',');
    const std::string head = spec.substr(0, comma);
    const std::string option = comma == std::string::npos ? "" : spec.substr(comma + 1);
    const std::size_t colon = head.find(':');
    const std::string name = head.substr(0, colon);
    bool custom_backward = false, tf32 = false;
    for (std::size_t at = 0; !option.empty() && at <= option.size();) {
        const std::size_t end = std::min(option.find(',', at), option.size());
        const std::string one = option.substr(at, end - at);
        if (one == "custom_backward") {
            custom_backward = true;
        } else if (one == "tf32") {
            tf32 = true;
        } else {
            CORA_FAIL(Error::wrong_value, "unknown backend option '" + one +
                                              "'; the options are custom_backward and tf32");
        }
        at = end + 1;
    }
#ifndef CORACPP_TORCH
    // the options are libtorch's: read, then unused in a build without it
    (void)custom_backward;
    (void)tf32;
#endif
    // Eigen has neither devices nor options.
    if (name == "eigen") {
        if (colon != std::string::npos || !option.empty()) {
            CORA_FAIL(Error::wrong_value,
                      "the eigen backend has no device or options: use 'eigen'");
        }
        return eigen_backend();
    }
    // The reference backend: float64 on the CPU, in the order of operations of the oracle.
    if (name == "lean") {
        if (colon != std::string::npos || !option.empty()) {
            CORA_FAIL(Error::wrong_value, "the lean backend has no device or options: use 'lean'");
        }
        return lean_backend();
    }
    // libtorch, where it is built in.
#ifdef CORACPP_TORCH
    if (name == "torch") {
        const std::string device = colon == std::string::npos ? "cpu" : head.substr(colon + 1);
        return torch_backend(torch_device(device), custom_backward, tf32);
    }
#endif
#ifdef CORACPP_TORCH
    const std::string others = "lean or torch";
#else
    const std::string others = "or lean (this build has no libtorch)";
#endif
    CORA_FAIL(Error::wrong_value, "no backend '" + name + "' in this build; use eigen, " + others);
}

// The backend that CORACPP_BACKEND names, else eigen.
const Tensor::Backend &aux_chosen_backend() {
    const char *env = std::getenv("CORACPP_BACKEND");
    const std::string name = env && *env ? env : "eigen";
    return backend(name);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Backends ----------------------------------------------------------------------------------------

// The backend of a spec, made once and kept for the program: a scope then holds a plain pointer.
const Tensor::Backend &backend(const std::string &spec) {
    // 1. one lock for all specs
    static std::mutex mutex;
    // 2. the backends made so far
    static std::map<std::string, std::shared_ptr<const Tensor::Backend>> made;
    // 3. made once at a time
    std::lock_guard<std::mutex> lock(mutex);
    // 4. the backend of the spec, if made
    auto it = made.find(spec);
    // 5. else made now
    if (it == made.end()) {
        it = made.emplace(spec, aux_make_backend(spec)).first;
    }
    // 6. result
    return *it->second;
}

// This thread's backend: a scope's, else the process default ($CORACPP_BACKEND, else eigen).


// Default -----------------------------------------------------------------------------------------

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

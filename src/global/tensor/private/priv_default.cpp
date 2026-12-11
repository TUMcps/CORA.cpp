// priv_default - the default backend and this thread's backend scope
//
// See also: priv_default.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_default.h"

#include "cora/global/tensor/tensor.h"

#include <atomic>
#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// The process default backend, made on first use; `priv_scoped` is this thread's scope (none: the
/// default).
std::atomic<const Tensor::Backend *> &priv_default() {
    // 1. the default, none until it is set
    static std::atomic<const Tensor::Backend *> current(nullptr);
    // 2. the default
    return current;
}

thread_local const Tensor::Backend *priv_scoped = nullptr;

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

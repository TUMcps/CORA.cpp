// priv_default - a helper of the functions of Tensor that several files share
//
// See also: priv_default.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_default.h"

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// The process default, made on first use, and this thread's scope (none: the default).
std::atomic<const Tensor::Backend *> &priv_default() {
    static std::atomic<const Tensor::Backend *> current(nullptr);
    return current;
}

thread_local const Tensor::Backend *priv_scoped = nullptr;

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

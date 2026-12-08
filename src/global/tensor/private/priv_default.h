// priv_default - a helper of the functions of Tensor that several files share
//
// See also: priv_default.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <atomic>
#include <cmath>
#include <cstdlib>

namespace cora {

/// The process default, made on first use, and this thread's scope (none: the default).
std::atomic<const Tensor::Backend *> &priv_default();

extern thread_local const Tensor::Backend *priv_scoped;

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

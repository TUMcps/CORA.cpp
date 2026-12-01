// priv_flip_signs - a helper of the functions of Tensor that several files share
//
// See also: priv_flip_signs.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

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

/// 1 where x < 0, else -1 times that plus one: the signs -1 and 1 that make x nonnegative.
Tensor priv_flip_signs(const Tensor &x);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

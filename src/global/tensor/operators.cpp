// operators - the operators of Tensor
//
// See also: tensor

// CORA.cpp only: the operators forward to the named operations

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_text.h"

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

// =======================================  operator<<  ======================================= //
// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

/// Prints the tensor.
std::ostream &operator<<(std::ostream &out, const Tensor &t) { return tensor_print(out, t); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

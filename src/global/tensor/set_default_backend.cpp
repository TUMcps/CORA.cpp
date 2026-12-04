// set_default_backend - the set_default_backend of Tensor
//
// Syntax:
//           set_default_backend(spec);
//
// Inputs:
//           spec - a std::string
//
// Outputs:
//           -
//
// See also: tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_default.h"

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

void set_default_backend(const std::string &spec) {
    // 1. the backend of the spec is the default
    priv_default().store(&backend(spec), std::memory_order_release);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

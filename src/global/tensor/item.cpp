// item - the item of Tensor
//
// Syntax:
//           res = T.item();
//
// Inputs:
//           -
//
// Outputs:
//           res - a double
//
// See also: tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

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

double Tensor::item() const {
    // 1. there is one entry
    if (numel() != 1) {
        CORA_FAIL(Error::wrong_value,
                  "CoraTensor::item: needs one entry, got " + priv_text(shape()));
    }
    // 2. the entry
    return data()[0];
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// tile - the tile of Tensor
//
// Syntax:
//           res = T.tile(reps);
//
// Inputs:
//           reps - a std::vector<int64_t>
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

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


// ===========================================  MAIN  =========================================== //

// x of shape (s0, s1, ...) as (1, s0, 1, s1, ...), broadcast to (r0, s0, r1, s1, ...).
Tensor Tensor::tile(const std::vector<int64_t> &reps) const {
    if (static_cast<int64_t>(reps.size()) != ndim())
        CORA_FAIL(Error::wrong_value, "CoraTensor::tile: give one repetition per axis");
    if (ndim() * 2 > Shape::kMaxRank)
        CORA_FAIL(Error::not_supported, "CoraTensor::tile: too many axes");
    Shape lifted, wide, out;
    for (int d = 0; d < ndim(); ++d) {
        lifted.push_back(1);
        lifted.push_back(shape()[d]);
        wide.push_back(reps[d]);
        wide.push_back(shape()[d]);
        out.push_back(reps[d] * shape()[d]);
    }
    return reshape(lifted).broadcast_to(wide).reshape(out);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

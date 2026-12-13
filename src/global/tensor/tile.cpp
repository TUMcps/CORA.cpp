// tile - copies of a tensor side by side along each axis
//
// The tensor is repeated reps[d] times along axis d, as MATLAB's repmat: each size n_d becomes
// reps[d] n_d. It is reshaped to (1, n0, 1, n1, ...), broadcast to (reps0, n0, reps1, n1, ...) and
// reshaped back, which needs 2 ndim axes at most the 8 of a Shape, else Error::not_supported; one
// repetition per axis is required, else Error::wrong_value. The backends agree exactly.
//
// Syntax:
//           R = T.tile(reps);
//
// Inputs:
//           T - a tensor (n0, n1, ...) of any shape, with at most 4 axes
//           reps - the number of copies along each axis, one per axis of T
//
// Outputs:
//           R - the tiled tensor (r0*n0, r1*n1, ...), r_d the repetitions of axis d
//
// See also: broadcast_to, concat

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <source_location>
#include <vector>

namespace cora {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Raises if there is not one repetition per axis, or too many axes for the lifted shape.
void aux_check_reps(const std::vector<int64_t> &reps, int64_t ndim,
                    const std::source_location &where = std::source_location::current()) {
    if (static_cast<int64_t>(reps.size()) != ndim) {
        CORA_FAIL_AT(Error::wrong_value, "give one repetition per axis", where);
    }
    if (ndim * 2 > Shape::kMaxRank) {
        CORA_FAIL_AT(Error::not_supported, "the tiled tensor would have too many axes", where);
    }
}

// The shapes (1, s0, 1, s1, ...), (r0, s0, r1, s1, ...) and (r0 s0, r1 s1, ...).
std::array<Shape, 3> aux_tile_shapes(const Shape &shape, const std::vector<int64_t> &reps) {
    Shape lifted, wide, out;
    for (int d = 0; d < shape.size(); ++d) {
        lifted.push_back(1);
        lifted.push_back(shape[d]);
        wide.push_back(reps[d]);
        wide.push_back(shape[d]);
        out.push_back(reps[d] * shape[d]);
    }
    return {lifted, wide, out};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// x of shape (s0, s1, ...) as (1, s0, 1, s1, ...), broadcast to (r0, s0, r1, s1, ...).
Tensor Tensor::tile(const std::vector<int64_t> &reps) const {
    // 1. one repetition per axis
    aux_check_reps(reps, ndim());
    // 2. the shapes before, during and after the repetition
    const auto [lifted, wide, out] = aux_tile_shapes(shape(), reps);
    // 3. repeat along the broadcast axes
    return reshape(lifted).broadcast_to(wide).reshape(out);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

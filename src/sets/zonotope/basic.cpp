// basic - the small functions of Zonotope: accessors and shape queries
//
// See also: zonotope

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The axes [from, to) of a shape, without a heap vector (these run on every set operation).
Shape aux_axes(const Shape &s, int64_t from, int64_t to) {
    Shape part;
    for (int64_t i = from; i < to; ++i) {
        part.push_back(s[i]);
    }
    return part;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// =======================================  elem_shape  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// the element and the batch dims of the center
Shape Zonotope::elem_shape() const {
    return aux_axes(c_.shape(), c_.ndim() - elem_rank_, c_.ndim());
}


// =======================================  batch_shape  ====================================== //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

/// The shape of the batch of sets, () for one set.
Shape Zonotope::batch_shape() const { return aux_axes(c_.shape(), 0, c_.ndim() - elem_rank_); }


// ===========================================  ids  ========================================== //
// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// the identifiers of the generators, empty without
const std::vector<int64_t> &Zonotope::ids() const noexcept {
    static const std::vector<int64_t> none;
    return id_ ? *id_ : none;
}


// ========================================  dim_impl  ======================================== //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// a matrix zonotope has as many dimensions as entries
int64_t Zonotope::dim_impl() const {
    int64_t n = 1;
    for (int64_t i = c_.ndim() - elem_rank_; i < c_.ndim(); ++i) {
        n *= c_.shape()[i];
    }
    return n;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

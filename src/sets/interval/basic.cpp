// basic - the small functions of Interval: accessors and shape queries
//
// See also: interval

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ==========================================  with  ========================================== //
// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

/// The interval of the given bounds, with the empty members of this one.
Interval Interval::with(Tensor inf, Tensor sup) const {
    return with_shape_of(Interval(std::move(inf), std::move(sup), elem_rank_, empty_), *this);
}


// ==================================  broadcast_to_elements  ================================= //
// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

/// The bounds broadcast to elements of the shape `full`, as vectors.
Interval Interval::broadcast_to_elements(const Shape &full) const {
    const Tensor inf = broadcast_elements(inf_, full), sup = broadcast_elements(sup_, full);
    return with_tensor_shape(Interval(inf, sup, 1, empty_), full);
}


// =========================================  of_both  ======================================== //
// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

/// The result of an operation on two intervals with the bounds inf and sup.
Interval Interval::of_both(const Interval &I2, Tensor inf, Tensor sup) const {
    Interval S(std::move(inf), std::move(sup), std::max(elem_rank_, I2.elem_rank_),
               empty_.either(I2.empty_));
    S.share_tensor_shape(I2);
    return with_shape_of(std::move(S), *this);
}


// =======================================  batch_shape  ====================================== //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The shape of the batch of intervals, () for one interval.
Shape Interval::batch_shape() const {
    Shape s;
    for (int64_t a = 0; a < inf_.ndim() - elem_rank_; ++a) {
        s.push_back(inf_.shape()[a]);
    }
    return s;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// basic - the small functions of Interval: accessors and shape queries
//
// See also: interval

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <cstdlib>
#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// ==========================================  with  ========================================== //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The interval of the given bounds, with the empty members of this one.
Interval Interval::with(Tensor inf, Tensor sup) const {
    return {std::move(inf), std::move(sup), elem_rank_, empty_};
}


// =======================================  elem_shape  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   19-November-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// the element axes are the last elem_rank_, the batch axes the ones before
Shape Interval::elem_shape() const {
    Shape s;
    for (int64_t a = inf_.ndim() - elem_rank_; a < inf_.ndim(); ++a) {
        s.push_back(inf_.shape()[a]);
    }
    return s;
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

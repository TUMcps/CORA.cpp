// elem_shape - the sizes of the element axes of an interval
//
// The element axes are the last one (a vector) or the last two (a matrix) of the bounds; the axes
// before them are the batch.
//
// Syntax:
//           Shape shape = I.elem_shape();
//
// Inputs:
//           I - an interval
//
// Outputs:
//           shape - the sizes of the element axes, {n} or {rows, cols}
//
// See also: interval, reshape

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/size.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Shape Interval::elem_shape() const {
    // check inputs
    InputChecks checks;

    // 1. room for the element axes
    Shape s;

    // 2. the last elem_rank_ axes of the bounds
    for (int64_t a = inf_.ndim() - elem_rank_; a < inf_.ndim(); ++a) {
        s.push_back(inf_.shape()[a]);
    }
    // 3. their sizes
    return s;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

// is_scalar - whether the elements of an interval are a single entry
//
// Every element axis has one entry: a vector of length 1 or a 1 by 1 matrix.
//
// Syntax:
//           bool single = I.is_scalar();
//
// Inputs:
//           I - an interval
//
// Outputs:
//           single - whether every size is 1
//
// See also: interval, reshape

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/isscalar.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"

#include <algorithm>
#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool Interval::is_scalar() const {
    // check inputs
    InputChecks checks;

    // 1. every size is 1
    const Shape shape = elem_shape();
    return std::all_of(shape.begin(), shape.end(), [](int64_t size) { return size == 1; });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

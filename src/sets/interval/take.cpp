// take - some entries of an interval
//
// The entries (of a vector), or the rows (axis -2) or columns (axis -1) of an interval matrix, at
// the indices, in their order; an index may repeat.
//
// Syntax:
//           Interval J = I.take(indices);
//           Interval J = I.take(indices, axis);
//
// Inputs:
//           I - an interval
//           indices - the positions, 0-based
//           axis - the element axis, counted from the end; optional, default -1
//
// Outputs:
//           J - the interval of those entries
//
// Guarantee: exact
//
// See also: assign, reshape

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@interval/subsref.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/private/priv_check_entries.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::take(const std::vector<int64_t> &indices, int axis) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_entries(*this, indices, axis);
    }

    // 1. the entries of both bounds
    const int a = int(inf_.ndim()) + axis;
    return with(inf_.take(indices, a), sup_.take(indices, a));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

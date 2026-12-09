// project - the interval enclosure of some coordinates of an interval
//
// The result has the bounds of the selected coordinates, in the order of dims. The checked entry
// ContSet::project refuses an interval matrix (Error::not_supported) and an empty dims or a
// coordinate outside 0..n-1 (Error::wrong_value).
//
// Syntax:
//           Ip = I.project(dims);
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n)
//           dims - the coordinates to keep, 0-based, each in 0..n-1
//
// Outputs:
//           Ip - the interval of dimension |dims| with bounds (batch..., |dims|)
//
// See also: vertices, Zonotope::project

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/set.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Interval::project_impl(const std::vector<int64_t> &dims) const {
    // 1. the coordinates of an interval, the rows of an interval matrix
    const int axis = -elem_rank_;
    // 2. the coordinates
    return with(inf_.take(dims, axis), sup_.take(dims, axis));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

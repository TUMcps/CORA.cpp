// project - the projection of a box onto some dimensions, as CORA's interval.project
//
// Syntax:
//           Ip = I.project(dims);
//
// Inputs:
//           dims - the dimensions to keep (0-based), in the order they should appear
//
// Outputs:
//           Ip - the box of the selected bounds; an interval matrix cannot be projected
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
#include "cora/global/error.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Interval::project_impl(const std::vector<int64_t> &dims) const {
    // 1. the coordinates of a box, the rows of an interval matrix
    const int axis = -elem_rank_;
    // 2. the coordinates
    return with(inf_.take(dims, axis), sup_.take(dims, axis));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

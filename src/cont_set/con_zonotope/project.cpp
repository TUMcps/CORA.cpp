// project - the projection of a constrained zonotope onto some dimensions
//
// The projection is exact: the center and the generators keep the selected coordinates and the
// constraints stay.
//
// Syntax:
//           S = cz.project(dims);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           dims - the dimensions to keep (0-based), in the order they appear; repeats are allowed
//
// Outputs:
//           S - the constrained zonotope of the selected coordinates
//
// See also: lift, Zonotope::project_impl

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/set.h"

#include <cstdint>
#include <vector>


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set ConZonotope::project_impl(const std::vector<int64_t> &dims) const {
    // 1. the projection
    return ConZonotope(c_.expand_dims(-1).take(dims, -2).squeeze(-1),
                       (G_.matrix_transpose().take(dims, -2)).matrix_transpose(), F_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

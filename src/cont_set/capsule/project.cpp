// project - the projection of a capsule onto some dimensions
//
// Center and generator are projected, the radius stays: the projection of a capsule is a capsule.
//
// Syntax:
//           Cres = C.project(dims);
//
// Inputs:
//           C - a capsule of dimension n
//           dims - the dimensions to keep, 0-based, in the order of the result
//
// Outputs:
//           Cres - the projected capsule
//
// See also: lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/set.h"
#include "cora/global/tensor/tensor.h"
#include "global/select.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Capsule::project_impl(const std::vector<int64_t> &dims) const {
    // 1. the rows of the identity that are kept, so it runs on every backend and has gradients
    const Tensor P = select_dims(cc(), dims, dim());
    // 2. capsule: center and generator projected
    return Capsule(Unchecked{}, P.matmul(cc()), P.matmul(gc()), rc(), empty_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

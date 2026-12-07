// factor_programs - the linear programs over the factors of a constrained zonotope
//
// The feasible set of the programs is the factor polytope {x | A x = b} inside the unit box
// |x|_inf <= 1. Not a batch.
//
// Syntax:
//           programs = cz.factor_programs();
//
// Inputs:
//           cz - constrained zonotope
//
// Outputs:
//           programs - the linear programs over the factors, which minimize or maximize a given
//             objective
//
// See also: Polytope::LinearPrograms, ConZonotope::interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of ConZonotope, split from con_zonotope.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// the factors in the unit box
Polytope::LinearPrograms ConZonotope::factor_programs() const {
    // 1. number of factors
    const auto m = std::size_t(G_.shape()[G_.ndim() - 2]);
    // 2. the programs over the unit box
    return F_.linear_programs(std::vector<double>(m, -1.0), std::vector<double>(m, 1.0));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

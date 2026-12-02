// project - the projection of a zonotope onto some dimensions, as CORA's zonotope.project
//
// Syntax:
//           Zp = Z.project(dims);
//
// Inputs:
//           dims - the dimensions to keep (0-based), in the order they should appear
//
// Outputs:
//           Zp - the zonotope {P x : x in Z}, exact: the selected rows of c and G
//
// See also: vertices, Interval::project

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"

#include "global/select.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Set Zonotope::project_impl(const std::vector<int64_t> &dims) const {
    // 1. the rows of the identity that are kept
    const Tensor P = select_dims(c_, dims, dim());
    // 2. center and generators mapped
    auto [c, G] = Tensor::zonotope_linear_map(P, c_, G_);
    // 3. zonotope
    return Zonotope(std::move(c), std::move(G));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

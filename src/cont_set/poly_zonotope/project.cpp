// project - the projection of a polynomial zonotope onto some dimensions
//
// Exact: the rows of c, G and GI are picked, the factors stay.
//
// Syntax:
//           S = pZ.project(dims);
//
// Inputs:
//           dims - the 0-based dimensions to keep, in this order
//
// Outputs:
//           S - the projection
//
// See also: linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "global/format.h"
#include "global/select.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set PolyZonotope::project_impl(const std::vector<int64_t> &dims) const {
    // 1. the rows of the identity that are kept, so it runs on every backend and has gradients
    const Tensor P = select_dims(c_, dims, dim());
    // 2. center and generators
    const auto [c, G] = Tensor::zonotope_linear_map(P, c_, G_);
    // 3. the projection
    return PolyZonotope(c, G, GI_.matmul(P.matrix_transpose()), E_, id_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

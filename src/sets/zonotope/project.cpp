// project - the projection of a zonotope onto some dimensions
//
// The projection of a zonotope is the zonotope of the selected rows of the center and the
// generators, so the result is exact.
//
// Syntax:
//           Zp = Z.project(dims);
//
// Inputs:
//           Z - a zonotope of dimension n
//           dims - the dimensions to keep, 0-based, in the order in which they appear
//
// Outputs:
//           Zp - the zonotope {P x | x in Z} of dimension len(dims)
//
// Guarantee: exact
//
// See also: vertices, Interval::project

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/project.m
// CORA: matrixSet/@matZonotope/plot.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include "global/select.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Zonotope::project_impl(const std::vector<int64_t> &dims) const {
    // 1. a matrix zonotope: its stacked entries, as CORA plots it
    if (elem_rank_ == 2) {
        return stacked().project_impl(dims);
    }
    // 2. the rows of the identity that are kept
    const Tensor P = select_dims(c_, dims, dim());
    // 3. center and generators mapped
    auto [c, G] = Tensor::zonotope_linear_map(P, c_, G_);
    // 4. zonotope
    return priv_keep_ids({std::move(c), std::move(G)}, *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

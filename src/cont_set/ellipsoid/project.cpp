// project - the projection of an ellipsoid onto some dimensions
//
// The projection is exact: P E for the rows P of the identity that are kept, Q becomes P Q P' and q
// becomes P q. The empty ellipsoid stays empty, with the new dimension.
//
// Syntax:
//           Eres = E.project(dims);
//
// Inputs:
//           E - ellipsoid of dimension n
//           dims - the dimensions to keep (0-based), in the order of the result
//
// Outputs:
//           Eres - the projected ellipsoid
//
// See also: lift, linear_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/set.h"
#include "cora/global/tensor/tensor.h"
#include "global/select.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Ellipsoid::project_impl(const std::vector<int64_t> &dims) const {
    // 1. empty
    if (priv_is_empty(*this)) {
        return Ellipsoid::empty(static_cast<int64_t>(dims.size()));
    }
    // 2. the selection
    const Tensor P = select_dims(q_, dims, dim());
    // 3. the projection
    return Ellipsoid(P.matmul(q_.expand_dims(-1)).squeeze(-1), priv_congruence(P, Q_), tol_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

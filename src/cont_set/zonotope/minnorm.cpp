// minnorm - the distance from the center of a zonotope to its boundary, and a point there
//
// val is the least offset of a facet from the center, 0 if the generators do not span the space;
// x is the center then. Not a batch.
//
// Syntax:
//           [val, x] = Z.minnorm();
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//
// Outputs:
//           val - the radius of the largest ball about the center that lies in the zonotope ()
//           x - the point on the nearest facet that is closest to the center (n)
//
// See also: norm, contains
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex Optimization", Cambridge University Press, 2004.

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      03-December-2026 (Tobias Ladner)

// CORA authors: Victor Gassmann
// CORA: contSet/@zonotope/minnorm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <string>
#include <utility>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::minnorm are wrong.
void aux_check_inputs(const Tensor &c) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("minnorm: facets of one zonotope at a time; it supports a single "
                              "zonotope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> Zonotope::minnorm() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_);
    }

    // 1. the polytope of Z - c, on columns: no zero generators
    const Zonotope compacted = compact();
    // 2. generators and center as columns
    const Tensor G = compacted.generators().matrix_transpose(), c = c_.expand_dims(-1);
    // 3. a flat zonotope has a facet at c
    if (G.shape().back() == 0 || G.matrix_rank(resolve_tol({}, G.dtype())) < dim()) {
        return {c.zeros_like({}), c_};
    }
    // 4. normals of the facets
    const Tensor C = priv_zonotope_facet_normals(compacted);
    // 5. the offset of each facet of Z - c: sum |C G|
    const Tensor offsets = C.matmul(G).abs_sum();
    // 6. the nearest facet (the first on a tie)
    const Tensor nearest = offsets.argmin(0);
    // 7. its offset
    const Tensor b = offsets.take(nearest, 0);
    // 8. distance
    const Tensor value = b.square().sqrt().squeeze(-1).squeeze(-1);
    // 9. distance, and the nearest point of the boundary, as a vector (n)
    return {value, (C.take(nearest, 0).matrix_transpose().multiply(b) + c).squeeze(-1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

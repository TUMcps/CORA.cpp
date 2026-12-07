// polytope - the halfspace form of a constrained zonotope
//
// The lifted zonotope [c; -b] + [G; A] x contains the points (point of the set, A x - b). Its
// facets, cut at 0 in the last coordinates, bound the set exactly in every dimension (the MATLAB
// implementation takes the vertices in the plane, docs/cora-differences.md). Not a batch.
//
// Syntax:
//           P = cz.polytope();
//
// Inputs:
//           cz - constrained zonotope of dimension n, not a batch
//
// Outputs:
//           P - the same set as {x | C x <= d}
//
// See also: zono_bundle, Polytope::con_zonotope
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::polytope are wrong.
void aux_check_inputs(const Tensor &c) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("polytope: it supports a single set, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope ConZonotope::polytope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_);
    }

    // 1. the facets of the lifted zonotope, cut at 0 in the constraint coordinates
    const Zonotope lifted = Zonotope(
        (Tensor::concat({c_.expand_dims(-1), priv_b_column(*this) * -1.0}, -2)).squeeze(-1),
        (Tensor::concat({G_.matrix_transpose(), A()}, -2)).matrix_transpose());
    // 2. the facets
    const auto [C, d] = priv_zonotope_halfspaces(lifted);
    // 3. cut at 0
    return {C.slice(-1, 0, dim()), d.squeeze(-1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

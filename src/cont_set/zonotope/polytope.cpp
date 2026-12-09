// polytope - the halfspace form of a zonotope
//
// The facets of the zonotope: the normals of the cross products of its generators with both signs
// and the support values as offsets, in a fixed order and arithmetic. A zonotope without generators
// is its interval; a degenerate one gives the facets of its projection onto the span of the
// generators and two halfspaces per flat direction. Not a batch.
//
// Syntax:
//           Polytope P = Z.polytope();
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//
// Outputs:
//           P - the same set as {x | C x <= d}, C = [C0; -C0]
//
// See also: Zonotope::simplex, ConZonotope::polytope, ZonoBundle::polytope
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Computing reachable sets of hybrid systems using a
//        combination of zonotopes and polytopes", Nonlinear Analysis: Hybrid Systems 4(2), 2010.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: contSet/@zonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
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

/// Raises if the inputs of Zonotope::polytope are wrong.
void aux_check_inputs(const Tensor &c) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("polytope: it supports a single zonotope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Zonotope::polytope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_);
    }

    // 1. halfspaces of the zonotope
    const auto [C, d] = priv_zonotope_halfspaces(*this);
    // 2. polytope
    return {C, d.squeeze(-1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

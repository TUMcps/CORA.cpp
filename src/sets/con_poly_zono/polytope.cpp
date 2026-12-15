// polytope - a polytope that encloses a constrained polynomial zonotope
//
// The polytope of the constrained zonotope that encloses the set (con_zonotope with the method
// and the contraction): the facets of the zonotope [c; -b] + [G; A] cut at 0 in the last
// coordinates (ConZonotope::polytope).
//
// Syntax:
//           P = cPZ.polytope();
//           P = cPZ.polytope(method);
//           P = cPZ.polytope(method, contraction);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           method - the enclosure of the constraints, as con_zonotope (optional):
//             "all" (default)   the intersection of "extend" and "linearize"
//             "extend"          the constraints as extra coordinates of the zonotope enclosure
//             "linearize"       the constraints linearized at the center of the factors
//           contraction - the contraction of the factors first (optional):
//             "linearize" (default)   rescale with the linearized constraints
//             "forwardBackward"       rescale by forward-backward propagation
//             "polynomial"            rescale by the polynomial in each factor
//             "interval"              rescale by interval Newton
//             "all"                   rescale by all of them
//             "none"                  no contraction
//
// Outputs:
//           P - a polytope that contains cPZ; Error::empty_set if the contraction shows that the
//             set is empty
//
// Guarantee: outer
//
// See also: con_zonotope, ConZonotope::polytope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"
#include "cora/global/settings.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the method or the contraction of polytope is unknown.
void aux_check_inputs(const std::string &method, const std::string &contraction) {
    priv_check_enclosure_methods(method, contraction);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope ConPolyZono::polytope(const std::string &method, const std::string &contraction) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, contraction);
    }

    // 1. the polytope of the enclosing constrained zonotope
    return con_zonotope(method, contraction).polytope();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

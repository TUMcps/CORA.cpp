// polytope - the halfspace form of a zonotope
//
// The facets of the zonotope: the normals of the cross products of its generators with both signs
// and the support values as offsets, in a fixed order and arithmetic. A zonotope without generators
// is its box; a degenerate one gives the facets of its projection onto the span of the
// generators and two halfspaces per flat direction. Their number grows with the generators to the
// power n - 1; the outer methods take the box of the zonotope and the box in its principal axes
// (Zonotope::reduce_pca), which have 2 n halfspaces each. Not a batch.
//
// Syntax:
//           Polytope P = Z.polytope();
//           Polytope P = Z.polytope(method);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           method - which polytope (optional):
//             "exact" (default)   the facets of the zonotope
//             "outer:tight"       the intersection of the two boxes
//             "outer:volume"      the box of less volume
//
// Outputs:
//           P - the same set as {x | C x <= d}, C = [C0; -C0], or a polytope that contains it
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

#include "cora/sets/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::polytope are wrong.
void aux_check_inputs(const Tensor &c, const std::string &method) {
    if (!methods::zonotope_polytope().has(method)) {
        CORA_FAIL(Error::wrong_value, "the method must be 'exact', 'outer:tight' or "
                                      "'outer:volume', got '" +
                                          method + "'");
    }
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single zonotope, not a batch"));
    }
}


// Methods -----------------------------------------------------------------------------------------

/// The box of the zonotope and the box in its principal axes: both, or the one of less volume.
Polytope aux_outer(const Zonotope &Z, bool both) {
    const Interval box = Z.interval();
    const Zonotope turned = Z.reduce_pca();
    if (both) {
        return box.polytope().intersect(turned.polytope());
    }
    return turned.volume().item() < Zonotope(box).volume().item() ? turned.polytope()
                                                                  : box.polytope();
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope priv_polytope_by(const Zonotope &Z, const std::string &method) {
    // check inputs
    InputChecks checks;

    // 1. few halfspaces around it
    if (method != "exact") {
        return aux_outer(Z, method == "outer:tight");
    }
    // 2. halfspaces of the zonotope
    const auto [C, d] = priv_zonotope_halfspaces(Z);
    // 3. polytope
    return {C, d.squeeze(-1)};
}


Polytope Zonotope::polytope(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_, method);
    }

    // 1. by the method of that name, of the library or an own one
    return methods::zonotope_polytope().call(method, *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

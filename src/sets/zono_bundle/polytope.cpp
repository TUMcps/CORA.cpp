// polytope - the halfspace form of a zonotope bundle
//
// The intersection of the polytopes of the members, each the facets of its zonotope. Not a batch.
//
// Syntax:
//           P = bundle.polytope();
//
// Inputs:
//           bundle - a zonotope bundle of dimension n, not a batch
//
// Outputs:
//           P - the same set as {x | A x <= b}
//
// See also: con_zonotope, Polytope::intersect

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonoBundle/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"
#include "cora/global/settings.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zono_bundle/private/priv.h"

#include <cstddef>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The polytope of one member: its facets C x <= d.
Polytope aux_member(const Zonotope &Z) { return Z.polytope(); }

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope ZonoBundle::polytope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_batch(Z_.front().center().expand_dims(-1));
        for (const Zonotope &Z : Z_) {
            priv_check_range({Z.center(), Z.generators()});
        }
    }

    // 1. the polytope of the first member
    Polytope P = aux_member(Z_.front());
    // 2. intersect it with the polytope of each further member
    for (std::size_t i = 1; i < Z_.size(); ++i) {
        P = P.intersect(aux_member(Z_[i]));
    }
    // 3. the polytope
    return P;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

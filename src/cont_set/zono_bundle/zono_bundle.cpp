// zono_bundle - the constructor of a zonotope bundle, checked, as CORA's zonoBundle
//
// CORA also takes an empty list (a bundle of dimension 0 that it treats as the empty set); the
// intersection of no sets is the whole space, so CORA.cpp refuses it.
//
// Syntax:
//           ZonoBundle bundle({Z1, Z2});
//
// Inputs:
//           zonotopes - a nonempty list of zonotopes of one dimension and one batch shape
//
// Outputs:
//           bundle - the intersection of the zonotopes
//
// See also: empty, Zonotope::Zonotope
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cont_set/zono_bundle/private/priv.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

ZonoBundle::ZonoBundle(std::vector<Zonotope> zonotopes)
    : ContSet(kClassId), Z_(std::move(zonotopes)) {
    detail::InputChecks checks; // ---
    CORA_CHECK_REFUSAL(priv_members_refusal(Z_));
    // end of input checks ---
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

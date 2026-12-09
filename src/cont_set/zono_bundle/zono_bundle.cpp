// zono_bundle - the constructor of a zonotope bundle, checked
//
//           bundle = {x | x in Z_i for every i = 1, ..., k}
//
// The members are kept as given. The intersection of no sets would be the whole space, so an empty
// list is refused. The bundle of another set is made by conversions.cpp, a bundle of one member by
// from, the empty set by empty, the set {0} by origin.
//
// Syntax:
//           ZonoBundle bundle(zonotopes);
//           ZonoBundle bundle(cz);
//           ZonoBundle bundle(P);
//           ZonoBundle bundle = ZonoBundle::from(Z);
//           ZonoBundle bundle = ZonoBundle::from(I);
//           ZonoBundle bundle = ZonoBundle::empty(n);
//           ZonoBundle bundle = ZonoBundle::origin(n);
//
// Inputs:
//           zonotopes - the members Z_1, ..., Z_k: a list of at least one zonotope, of one
//             dimension and one batch shape (Error::wrong_input_in_constructor otherwise)
//           cz - a constrained zonotope of dimension n
//           P - a bounded polytope of dimension n
//           Z - a zonotope of dimension n
//           I - an interval of dimension n, not empty
//           n - the dimension, at least 1 for empty and origin
//
// Outputs:
//           bundle - the intersection of the zonotopes; the one of cz or P; the bundle of the one
//             member Z or I; the empty set (two members without a common point); the set {0}
//
// See also: empty, origin, from, conversions
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cont_set/zono_bundle/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"

#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ZonoBundle::ZonoBundle(std::vector<Zonotope> zonotopes)
    : ContSet(kClassId), Z_(std::move(zonotopes)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_members(Z_);
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

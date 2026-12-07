// enlarge - a zonotope bundle with every member scaled about its own center
//
// Not the enlargement of the intersection about a common center.
//
// Syntax:
//           Set R = bundle.enlarge(factor);
//
// Inputs:
//           factor - a number or a vector (..., n): the scaling of every coordinate
//
// Outputs:
//           R - the bundle of the enlarged members
//
// See also: ContSet::enlarge

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/enlarge.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set ZonoBundle::enlarge_impl(const Tensor &factor) const {
    // 1. the enlarged members
    std::vector<Zonotope> enlarged;
    // 2. room for one result per member
    enlarged.reserve(Z_.size());
    // 3. each member enlarged
    for (const Zonotope &Z : Z_) {
        enlarged.push_back(Z.enlarge(factor).as<Zonotope>());
    }
    // 4. the bundle
    return ZonoBundle(std::move(enlarged));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

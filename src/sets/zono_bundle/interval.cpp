// interval - the interval enclosure of a zonotope bundle
//
// The intersection of the interval enclosures of the members: an enclosure, in general not the
// smallest interval.
//
// Syntax:
//           I = bundle.interval();
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//
// Outputs:
//           I - an interval of dimension n that contains the bundle, empty if the intervals of the
//             members do not meet
//
// Guarantee: outer
//
// See also: Zonotope::interval, con_zonotope
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Zonotope bundles for the efficient computation of reachable
//        sets", CDC 2011.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/sets/zono_bundle/zono_bundle.h"

#include <cstddef>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval ZonoBundle::interval_impl() const {
    // 1. the interval enclosure of the first member
    Interval I = Z_.front().interval();
    // 2. intersect it with the interval enclosure of each further member
    for (std::size_t i = 1; i < Z_.size(); ++i) {
        I = I.intersect(Z_[i].interval());
    }
    // 3. the interval
    return I;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

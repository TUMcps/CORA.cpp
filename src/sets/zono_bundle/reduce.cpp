// reduce - a zonotope bundle with fewer generators in every member
//
// Every member is reduced on its own, which only enlarges it, so the intersection grows: the result
// is an enclosure. The methods are those of Zonotope::reduce, which checks the order and the name.
//
// Syntax:
//           R = bundle.reduce();
//           R = bundle.reduce(order);
//           R = bundle.reduce(order, method);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           order - the largest number of generators per dimension, at least 1 (Error::wrong_value
//             otherwise); optional, default 1; for the method "adaptive" the share of the norm of
//             the box of a member that the distance may reach
//           method - how a member is reduced (optional):
//             "girard" (default)   Girard's method
//             "adaptive"           as many generators boxed as the share allows
//             any other method of Zonotope::reduce
//
// Outputs:
//           R - a bundle of the reduced members
//
// See also: Zonotope::reduce

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/reduce.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"

#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every member reduced by the method.
ZonoBundle aux_reduced(const std::vector<Zonotope> &members, const std::string &method,
                       double order) {
    std::vector<Zonotope> reduced;
    reduced.reserve(members.size());
    for (const Zonotope &Z : members) {
        reduced.push_back(Z.reduce(method, order));
    }
    return ZonoBundle(std::move(reduced));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::reduce(double order, const std::string &method) const {
    // check inputs
    InputChecks checks;

    // 1. the zonotope checks the order and the method
    checks.hand_over();

    // 2. every member reduced
    return aux_reduced(Z_, method, order);
}

Set ZonoBundle::reduce_impl(int order) const { return aux_reduced(Z_, "girard", order); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

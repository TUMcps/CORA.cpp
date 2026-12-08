// reduce - a zonotope bundle with fewer generators in every member
//
// Every member is reduced on its own, which only enlarges it, so the intersection grows: the result
// is an enclosure.
//
// Syntax:
//           R = bundle.reduce();
//           R = bundle.reduce(order);
//           R = bundle.reduce(order, method);
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//           order - the largest number of generators per dimension, at least 1 (Error::wrong_value
//             otherwise); optional, default 1
//           method - how a member is reduced (optional):
//             "girard" (default)   Girard's method; any other string is Error::not_supported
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

#include "cora/cont_set/set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Every member reduced to the order.
ZonoBundle aux_reduced(const std::vector<Zonotope> &members, int order) {
    std::vector<Zonotope> reduced;
    reduced.reserve(members.size());
    for (const Zonotope &Z : members) {
        reduced.push_back(Z.reduce(order));
    }
    return ZonoBundle(std::move(reduced));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::reduce are wrong.
void aux_check_inputs(int order, const std::string &method) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "reduce: the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(method == "girard")) {
        CORA_FAIL(Error::not_supported,
                  "reduce: the method '" + method + "' is not supported; use \"girard\"");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::reduce(int order, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(order, method);
    }

    // 1. every member reduced
    return aux_reduced(Z_, order);
}

Set ZonoBundle::reduce_impl(int order) const { return aux_reduced(Z_, order); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

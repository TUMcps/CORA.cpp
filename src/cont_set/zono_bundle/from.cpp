// from - a zonotope or an interval as a zonotope bundle
//
// A bundle of one member. A member is a zonotope, so an interval goes through its zonotope.
//
// Syntax:
//           bundle = ZonoBundle::from(Z);
//           bundle = ZonoBundle::from(I);
//
// Inputs:
//           Z - a zonotope of dimension n
//           I - an interval of dimension n, not empty (Error::not_supported otherwise)
//
// Outputs:
//           bundle - the same set, one member
//
// See also: ZonoBundle::ZonoBundle, Interval::zonotope

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/zonoBundle.m
// CORA: contSet/@interval/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ZonoBundle::from are wrong.
void aux_check_inputs(const Interval &I) {
    if (!(!I.is_empty())) {
        CORA_FAIL(Error::not_supported, std::string("from: the empty interval has no zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::from(const Zonotope &Z) {
    // check inputs
    InputChecks checks;

    // 1. a zonotope is a bundle of one member
    return ZonoBundle({Z});
}

ZonoBundle ZonoBundle::from(const Interval &I) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(I);
    }

    // 1. the interval as a zonotope in a bundle of one
    return ZonoBundle({I.zonotope()});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

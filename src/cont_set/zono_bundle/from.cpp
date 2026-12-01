// from - a zonotope or a box as a zonotope bundle, as CORA's zonoBundle(Z) conversions
//
// A bundle of one member; a member of CORA.cpp is a zonotope, so a box goes through its zonotope.
//
// Syntax:
//           ZonoBundle bundle = ZonoBundle::from(Z);   ZonoBundle bundle = ZonoBundle::from(I);
//
// Inputs:
//           Z - a zonotope
//           I - a box (nonempty)
//
// Outputs:
//           bundle - the same set
//
// See also: ZonoBundle::ZonoBundle, Interval::zonotope

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/zonoBundle.m
// CORA: contSet/@interval/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zono_bundle/zono_bundle.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

ZonoBundle ZonoBundle::from(const Zonotope &Z) {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return ZonoBundle({Z});
}

ZonoBundle ZonoBundle::from(const Interval &I) {
    detail::InputChecks checks; // ---
    CORA_CHECK(!I.is_empty(), Error::not_supported,
               [] { return std::string("from: the empty box has no zonotope"); });
    // end of input checks ---

    return ZonoBundle({I.zonotope()});
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

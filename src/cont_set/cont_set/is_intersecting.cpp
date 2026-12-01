// is_intersecting - whether two sets intersect, as CORA's contSet.isIntersecting
//
// Syntax:
//           res = is_intersecting(S1, S2);
//           res = is_intersecting(S1, S2, tol);
//
// Inputs:
//           S1, S2 - sets of one dimension
//           tol - how far apart the sets may be; default: the repository tolerance
//
// Outputs:
//           res - true if S1 and S2 + tol * B_inf intersect (B_inf the unit box)
//
// See also: registry, contains

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   03-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/isIntersecting.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/registry.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

bool is_intersecting(const ContSet &S1, const ContSet &S2, Tol tol) {
    detail::Entry entry;
    const detail::Refusal r = detail::refusal(BinaryOp::is_intersecting, S1, S2, tol);
    CORA_CHECK(!r, r->first, [&] { return r->second; });
    entry.release();
    return detail::is_intersecting_impl(S1, S2, tol);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

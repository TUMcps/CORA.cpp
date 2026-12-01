// is_intersecting - whether a set meets the empty set, as CORA's emptySet.isIntersecting_
//
// Syntax:
//           bool b = E.is_intersecting(S);
//           bool b = E.is_intersecting(S, tol);
//           bool b = E.is_intersecting(S, method);
//           bool b = E.is_intersecting(S, method, tol);
//
// Inputs:
//           S - a set of the dimension of E
//           tol - nonnegative, default: the repository tolerance; relaxes nothing here
//           method - a string
//
// Outputs:
//           b - false: the empty set has no point in common with any set
//
// See also: intersect, Interval::is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

bool EmptySet::is_intersecting(const ContSet &S, Tol tol_arg) const {
    detail::Entry entry;
    CORA_CHECK(S.dim() == n_, Error::dimension_mismatch, [&] {
        return "is_intersecting: the sets differ in dimension, " + std::to_string(n_) + " and " +
               std::to_string(S.dim());
    });
    resolve_tol(entry, tol_arg, S.center().dtype(), "is_intersecting"); // checks tol only
    return false;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

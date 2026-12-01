// isequal - whether a set is the empty set of the same dimension, as CORA's emptySet.isequal
//
// Another dimension gives false, as CORA (no error).
//
// Syntax:
//           bool b = E.isequal(S);   bool b = E.isequal(S, tol);
//
// Inputs:
//           S - a set
//           tol - nonnegative, default: the repository tolerance; relaxes nothing here
//
// Outputs:
//           b - true if S is empty and has the dimension of E
//
// See also: contains, Interval::isequal

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/empty_set/private/priv_is_empty_set.h"
#include "cora/cont_set/empty_set/empty_set.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

bool EmptySet::isequal(const ContSet &S, Tol tol_arg) const {
    detail::InputChecks checks;                                  // ---
    resolve_tol(checks, tol_arg, S.center().dtype(), "isequal"); // checks tol only
    // end of input checks ---

    return S.dim() == n_ && priv_is_empty_set(S);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

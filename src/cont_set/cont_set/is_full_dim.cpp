// is_full_dim - whether a set has a nonempty interior, as CORA's contSet.isFullDim
//
// Syntax:
//           res = S.is_full_dim();   res = S.is_full_dim(tol);
//
// Inputs:
//           S - set
//           tol - relaxes the width or rank test of the class; default: the repository tolerance
//
// Outputs:
//           res - true if the set is not contained in a lower-dimensional subspace
//
// See also: is_bounded, Interval::is_full_dim, Zonotope::is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@contSet/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cora/cont_set/cont_set.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

bool ContSet::is_full_dim(Tol tol) const {
    detail::InputChecks checks; // ---
    static_cast<void>(resolve_tol(checks, tol, center_impl().dtype(), "is_full_dim"));
    checks.hand_over();
    // end of input checks ---

    return is_full_dim_impl(tol);
}

bool ContSet::is_full_dim_impl(Tol) const { priv_noops("is_full_dim", *this); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

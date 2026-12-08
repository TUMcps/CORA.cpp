// isequal - whether a set is the empty set of the same dimension
//
// A set of another dimension is not equal (false, no error).
//
// Syntax:
//           b = E.isequal(S);
//           b = E.isequal(S, tol);
//
// Inputs:
//           E - the empty set of dimension n
//           S - a set
//           tol - nonnegative; checked, changes nothing; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           b - whether S is empty and has dimension n
//
// See also: contains, Interval::isequal

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/empty_set/private/priv_is_empty_set.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of EmptySet::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, const ContSet &S) {
    check_tol(tol_arg, S.center().dtype(), "isequal");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool EmptySet::isequal(const ContSet &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, S);
    }

    // 1. checks tol only
    resolve_tol(tol_arg, S.center().dtype());

    // 2. equal if empty too
    return S.dim() == n_ && priv_is_empty_set(S);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

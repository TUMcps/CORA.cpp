// isequal - whether a set is the empty set of the same dimension, as CORA's emptySet.isequal
//
// Another dimension gives false, as CORA (no error).
//
// Syntax:
//           bool b = E.isequal(S);
//           bool b = E.isequal(S, tol);
//
// Inputs:
//           S - a set
//           tol - nonnegative, default: the repository tolerance; relaxes nothing here
//
// Outputs:
//           b - true if S is empty and has the dimension of E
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

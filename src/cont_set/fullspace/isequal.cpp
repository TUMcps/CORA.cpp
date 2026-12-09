// isequal - whether a set is the whole space
//
// A set is equal if it is a Fullspace of the same dimension, or an Interval of that dimension with
// all bounds infinite. Any other set, a point and another dimension give false; an empty interval
// is not the whole space. The tolerance is checked and changes nothing.
//
// Syntax:
//           b = F.isequal(S);
//           b = F.isequal(S, tol);
//
// Inputs:
//           F - the whole space of dimension n
//           S - a set; a point p is the interval [p, p]
//           tol - nonnegative; checked, changes nothing; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           b - whether S is R^n
//
// See also: Interval::isequal

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Fullspace::isequal are wrong.
void aux_check_inputs(const Tol &tol) { check_tol(tol, "isequal"); }

} // namespace


// ===========================================  MAIN  =========================================== //

bool Fullspace::isequal(const ContSet &S, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. dimension
    if (S.dim() != n_) {
        return false;
    }
    // 2. itself
    if (S.class_id() == ClassId::fullspace) {
        return true;
    }
    // 3. only the unbounded interval
    if (S.class_id() != ClassId::interval) {
        return false;
    }
    // 4. infinite bounds must agree exactly, so only the interval (-Inf, Inf)^n matches
    return static_cast<const Interval &>(S).isequal(Interval::unbounded(n_), 0.0).all();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

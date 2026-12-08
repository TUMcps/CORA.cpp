// isequal - whether a set is the whole space, as CORA's fullspace.isequal
//
// False for any other set, a point or another dimension. An empty interval is not the whole space
// (CORA says it is).
//
// Syntax:
//           bool b = F.isequal(S);
//           bool b = F.isequal(S, tol);
//
// Inputs:
//           S - a set (a point p: the interval [p, p])
//           tol - checked and otherwise unused; default: the repository tolerance
//
// Outputs:
//           b - true for a Fullspace or an Interval of that dimension with all bounds infinite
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
    // 3. only the unbounded box
    if (S.class_id() != ClassId::interval) {
        return false;
    }
    // 4. infinite bounds must agree exactly, so only the box (-Inf, Inf)^n matches
    return static_cast<const Interval &>(S).isequal(Interval::unbounded(n_), 0.0).all();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

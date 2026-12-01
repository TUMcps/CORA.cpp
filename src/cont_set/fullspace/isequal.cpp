// isequal - whether a set is the whole space, as CORA's fullspace.isequal
//
// False for any other set, a point or another dimension. An empty interval is not the whole space
// (CORA says it is).
//
// Syntax:
//           bool b = F.isequal(S);   bool b = F.isequal(S, tol);
//
// Inputs:
//           S - a set (a point p: the interval [p, p])
//           tol - checked and otherwise unused; default: the repository tolerance
//
// Outputs:
//           b - true for a Fullspace or an Interval of that dimension with all bounds infinite
//
// See also: Interval::isequal

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"

namespace cora {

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
    if (checks.on()) aux_check_inputs(tol);

    if (S.dim() != n_) return false;
    if (S.class_id() == ClassId::fullspace) return true;
    if (S.class_id() != ClassId::interval) return false;
    // infinite bounds must agree exactly, so only the box (-Inf, Inf)^n matches
    return static_cast<const Interval &>(S).isequal(Interval::unbounded(n_), 0.0).all();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

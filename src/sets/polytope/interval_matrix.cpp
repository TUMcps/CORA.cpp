// interval_matrix - the interval matrix around a matrix polytope
//
// The least and the largest value of every entry over the vertex matrices, rebuilt from its center
// and radius. interval() of a matrix polytope is the box of the stacked
// entries, a vector interval of dimension r c.
//
// Syntax:
//           I = A.interval_matrix();
//
// Inputs:
//           A - a matrix polytope with vertex matrices (r, c) and at least one vertex
//
// Outputs:
//           I - an interval matrix (batch..., r, c) that contains A
//
// Guarantee: outer
//
// See also: Polytope::matrix, Interval::interval_matrix

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matPolytope/intervalMatrix.m
// CORALean: ContSet/Conversion/Float/Operations/VPolytope_to_IntervalMatrix.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::interval_matrix are wrong.
void aux_check_inputs(const Polytope &self) {
    if (!(self.elem_rank() == 2 && self.V().size(-2) > 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a matrix polytope with a vertex (Polytope::matrix)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Polytope::interval_matrix() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the box of the stacked vertices
    const Interval box = interval();
    // 2. its bounds as matrices, rebuilt from center and radius
    return Interval::matrix(priv_unstack_columns(box.inf(), rows_),
                            priv_unstack_columns(box.sup(), rows_))
        .interval_matrix();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

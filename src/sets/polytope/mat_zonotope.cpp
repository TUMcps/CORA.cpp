// mat_zonotope - a matrix zonotope that holds a matrix polytope
//
// Zonotope::enclose_points ("maiga") of the stacked vertex matrices, without its zero generators,
// read back as matrices. Outer: every vertex lies in the box of the frame, so the hull does.
//
// Syntax:
//           Z = A.mat_zonotope();
//
// Inputs:
//           A - a matrix polytope with vertex matrices (r, c), at least one vertex; not a batch
//
// Outputs:
//           Z - a matrix zonotope that contains A
//
// Guarantee: outer
//
// See also: Zonotope::enclose_points, Polytope::matrix

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matPolytope/matZonotope.m
// CORALean: ContSet/Conversion/Real/Operations/VPolytope_to_MatZonotope.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::mat_zonotope are wrong.
void aux_check_inputs(const Polytope &self) {
    if (!(self.elem_rank() == 2 && self.V().ndim() == 2 && self.V().size(0) > 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("one matrix polytope with a vertex (Polytope::matrix)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Polytope::mat_zonotope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the zonotope around the stacked vertices, without its zero generators
    const Zonotope Z = Zonotope::enclose_points(V_).compact("zeros");
    // 2. the center and the generators as matrices
    return Zonotope::matrix(priv_unstack_columns(Z.center(), rows_),
                            priv_unstack_columns(Z.generators(), rows_));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

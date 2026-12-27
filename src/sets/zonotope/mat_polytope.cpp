// mat_polytope - a matrix zonotope as the matrix polytope of its corners
//
// The corner matrices C +- G_1 +- ... +- G_h, without repetition (Zonotope::vertex_matrices); at
// most 20 generators. CORA lists the extreme ones among them, the hull is the same.
//
// Syntax:
//           A = Z.mat_polytope();
//
// Inputs:
//           Z - a matrix zonotope with center (r, c); not a batch
//
// Outputs:
//           A - the matrix polytope of the corner matrices: the same set
//
// See also: Polytope::matrix, Zonotope::vertex_matrices

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matZonotope/matPolytope.m
// CORALean: ContSet/Conversion/Float/Operations/Zonotope_to_MatPolytope.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::mat_polytope are wrong.
void aux_check_inputs(const Zonotope &self) {
    if (!(self.elem_rank() == 2 && self.center().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("one matrix zonotope"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Zonotope::mat_polytope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the matrix polytope of the corner matrices
    return Polytope::matrix(vertex_matrices().front());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

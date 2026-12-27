// vertex_matrices - the vertex matrices of a matrix polytope
//
// The matrices as they are held, in their order and with their repetitions.
//
// Syntax:
//           W = A.vertex_matrices();
//
// Inputs:
//           A - a matrix polytope with vertex matrices (r, c)
//
// Outputs:
//           W - the vertex matrices (batch..., p, r, c)
//
// See also: Polytope::matrix, Interval::vertex_matrices, Zonotope::vertex_matrices

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matPolytope/vertices.m
// CORA: matrixSet/@matPolytope/numverts.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/zonotope/private/priv_stacking.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::vertex_matrices are wrong.
void aux_check_inputs(const Polytope &self) {
    if (!(self.elem_rank() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("a matrix polytope (Polytope::matrix)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor Polytope::vertex_matrices() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. every stacked vertex read column by column
    return priv_unstack_columns(V_, rows_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

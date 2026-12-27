// mat_polytope - an interval matrix as the matrix polytope of its corners
//
// plot(fig, I.mat_polytope()) draws an interval matrix, its entries stacked column by column.
// The corner matrices of the interval matrix, without repetition (Interval::vertex_matrices); at
// most 20 entries.
//
// Syntax:
//           A = I.mat_polytope();
//
// Inputs:
//           I - an interval matrix with bounds (r, c); not a batch
//
// Outputs:
//           A - the matrix polytope of the corner matrices: the same set
//
// See also: Polytope::matrix, Interval::vertex_matrices

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@intervalMatrix/matPolytope.m
// CORA: matrixSet/@intervalMatrix/plot.m
// CORALean: ContSet/Conversion/Float/Operations/Interval_to_MatPolytope.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::mat_polytope are wrong.
void aux_check_inputs(const Interval &self) {
    if (!(self.elem_rank() == 2 && self.inf().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("one interval matrix"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Interval::mat_polytope() const {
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

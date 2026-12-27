// stacked - a matrix polytope as the polytope of its stacked matrices
//
// Every vertex matrix column by column, as one vector of dimension r c: the set is the same, so
// plot(fig, A) and the operations of a polytope act on these vectors, among them representsa and
// representsa_as of the matrix polytope. Exact.
//
// Syntax:
//           P = A.stacked();
//
// Inputs:
//           A - a matrix polytope with vertex matrices (r, c)
//
// Outputs:
//           P - the polytope of dimension r c in vertex form
//
// See also: Polytope::matrix, Zonotope::stacked

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matPolytope/polytope.m
// CORA: matrixSet/@matPolytope/plot.m
// CORA: matrixSet/@matPolytope/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/polytope/polytope.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::stacked are wrong.
void aux_check_inputs(const Polytope &self) {
    if (!(self.elem_rank() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("a matrix polytope (Polytope::matrix)"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::stacked() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the vertices are held stacked: only the shape of the matrices is dropped
    Polytope P = *this;
    P.elem_rank_ = 1;
    P.rows_ = 0;
    // 2. the polytope of dimension r c
    return P;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

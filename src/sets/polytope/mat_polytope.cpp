// mat_polytope - the vertices of a polytope as matrices of one column
//
// Every vertex of the polytope as a matrix (n, 1): the same set, exact. A halfspace polytope
// computes its vertices first.
//
// Syntax:
//           A = P.mat_polytope();
//
// Inputs:
//           P - a bounded polytope of dimension n; not a batch
//
// Outputs:
//           A - the matrix polytope with vertex matrices (n, 1)
//
// See also: Polytope::matrix, Zonotope::mat_zonotope

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: contSet/@polytope/matPolytope.m
// CORALean: ContSet/VPolytope/Float/Operations/MatPolytope.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::mat_polytope are wrong.
void aux_check_inputs(const Polytope &self) {
    if (!(self.elem_rank() == 1 && (self.is_v_rep() ? self.V() : self.A()).ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("one polytope of vectors"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::mat_polytope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the vertices held, else computed; each as a column
    return matrix((is_v_rep() ? V_ : vertices()).expand_dims(-1));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

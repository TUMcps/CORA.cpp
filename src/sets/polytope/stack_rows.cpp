// stack_rows - the rows of two polytopes stacked
//
// The result has the inequalities of P, then those of P2, and the equalities likewise: the
// intersection, with no row dropped or merged (intersect returns P itself when P2 is R^n). A
// polytope in vertex form is converted to halfspaces first (not a batch). The result is empty where
// either set is flagged empty.
//
// Syntax:
//           Pres = P.stack_rows(P2);
//
// Inputs:
//           P - polytope of dimension n
//           P2 - polytope of dimension n, of the batch shape of P
//
// Outputs:
//           Pres - the intersection of P and P2, in halfspace form
//
// See also: intersect, lift

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the factor rows of a constrained zonotope
// CORA.cpp: coracpp/polytope/factor_rows
// CORALean: ContSet/HPolytope/Float/Operations/StackRows.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "global/format.h"

#include <algorithm>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Why the rows do not stack, if they do not: one dimension and one batch shape.
void aux_check_inputs(const Polytope &P1, const Polytope &P2) {
    const Shape a = (P1.is_h_rep() ? P1.A() : P1.V()).shape(),
                b = (P2.is_h_rep() ? P2.A() : P2.V()).shape();
    if (P1.dim() != P2.dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(P1.dim()) + " and " +
                                                 std::to_string(P2.dim()));
    }
    if (a.size() != b.size() || !std::equal(a.begin(), a.end() - 2, b.begin())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets must have the same batch shape, got " +
                                                 shape_text(a) + " and " + shape_text(b));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::stack_rows(const Polytope &P2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P2);
    }

    // 1. the halfspaces of both
    const Constraints C1 = constraints(), C2 = P2.constraints();
    // 2. the rows of both
    return Polytope(Parts{Tensor::concat({C1.A, C2.A}, -2), Tensor::concat({C1.b, C2.b}, -1),
                          Tensor::concat({C1.Ae, C2.Ae}, -2), Tensor::concat({C1.be, C2.be}, -1),
                          Tensor(), empty_.either(P2.empty_mask())});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

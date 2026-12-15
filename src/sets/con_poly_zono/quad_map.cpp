// quad_map - the image of a constrained polynomial zonotope under a quadratic map
//
// The polynomial part is mapped by PolyZonotope::quad_map: z_i = x' Q[i] x, the dependent part
// exact over the same factors, the independent part enclosed. The image keeps the factors and
// their identifiers, so the constraints stay as they are.
//
// Syntax:
//           S = cPZ.quad_map(Q);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           Q - the matrices (n, n) of the map, one per output coordinate
//
// Outputs:
//           S - a constrained polynomial zonotope of dimension Q.size() that contains the image,
//             equal to it without independent generators
//
// Guarantee: outer
//
// See also: PolyZonotope::quad_map, linear_map

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"

#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if a matrix of Q is not (n, n) or Q is empty.
void aux_check_inputs(const ConPolyZono &S, const std::vector<Tensor> &Q) {
    if (!(!Q.empty())) {
        CORA_FAIL(Error::wrong_value, "Q must hold at least one matrix");
    }
    for (const Tensor &q : Q) {
        if (!(q.ndim() == 2 && q.shape()[0] == S.dim() && q.shape()[1] == S.dim())) {
            CORA_FAIL(Error::dimension_mismatch, "every matrix of Q must be (n, n)");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::quad_map(const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Q);
    }

    // 1. the image of the polynomial part on the same factors, the constraints kept
    return {poly_part().quad_map(Q), cons_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

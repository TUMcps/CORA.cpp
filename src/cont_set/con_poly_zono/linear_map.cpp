// linear_map - the image of a constrained polynomial zonotope under a matrix
//
// The polynomial part is mapped (PolyZonotope::linear_map: the center and both generator blocks);
// the constraint is on the factors and stays. The image is exact.
//
// Syntax:
//           S = cPZ.linear_map(M);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           M - a matrix (k, n)
//
// Outputs:
//           S - the image, of dimension k
//
// See also: plus

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;

    // 1. the map acts on the polynomial part, the constraints stay
    return {poly_.linear_map(M), cons_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

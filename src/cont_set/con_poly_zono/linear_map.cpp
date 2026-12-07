// linear_map - the image M * cPZ of a constrained polynomial zonotope, as CORA's mtimes
//
// The polynomial part is mapped (PolyZonotope::linear_map: the center and both generator blocks,
// in CORALean's order); the constraint is on the factors and stays.
//
// Syntax:
//           S = cPZ.linear_map(M);
//           S = M * cPZ;
//
// Inputs:
//           M - (k, n) matrix
//
// Outputs:
//           S - the image, k dimensions
//
// See also: con_poly_zono.h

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

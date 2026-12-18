// is_full_dim - whether a constrained polynomial zonotope has the dimension of its space
//
// The set is full-dimensional if the dependent and independent generators together span R^n (rank
// n); an empty set is not. The constraints are not taken into account (as in CORA), so the answer
// is true for a set whose generators span the space but whose constraints cut it to a lower
// dimension.
//
// Syntax:
//           bool res = cPZ.is_full_dim();
//           bool res = cPZ.is_full_dim(tol);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope
//           tol - tolerance of the emptiness test; optional, default the repository tolerance
//
// Outputs:
//           res - whether the generators span R^n and the set is not empty
//
// See also: representsa, PolyZonotope::is_full_dim

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool ConPolyZono::is_full_dim_impl(Tol tol) const {
    // 1. an empty set has no dimension
    if (representsa("emptySet", tol)) {
        return false;
    }
    // 2. the generators span the space
    const Tensor all = Tensor::concat({generators(), independent_generators()}, 0);
    return all.matrix_rank() == dim();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

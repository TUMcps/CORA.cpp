// interval - a box that holds a constrained polynomial zonotope, as CORA's interval
//
// c -+ sum |G| -+ sum |GI|, each sum over the generators from the last (CORALean's
// ConPolyZono.interval: the constraint dropped). CORA bounds the constrained zonotope of the set
// by linear programs, which is tighter. support_function is the zonotope's, an upper bound.
//
// Syntax:
//           I = cPZ.interval();
//           s = cPZ.support_function(d);
//
// Inputs:
//           d - directions (..., n)
//
// Outputs:
//           I - the box
//           s - upper bounds of the support function
//
// See also: con_poly_zono.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/interval.m
// CORA: contSet/@conPolyZono/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/tensor/tensor.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval ConPolyZono::interval_impl() const {
    // 1. the reach of each block of generators
    const Tensor r_dep = generators().abs().sum(0), r_indep = independent_generators().abs().sum(0);
    // 2. the box around the center
    return {c() - r_dep - r_indep, c() + r_dep + r_indep};
}

Tensor ConPolyZono::support_function_impl(const Tensor &d) const {
    // 1. the support function of the zonotope
    return zonotope().support_function(d);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

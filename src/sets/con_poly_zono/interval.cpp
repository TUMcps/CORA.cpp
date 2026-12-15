// interval - an interval that holds a constrained polynomial zonotope
//
// The interval is
//
//           c -+ sum |G| -+ sum |GI|
//
// with the sums over the generators of both blocks; the constraint is ignored. A tighter interval
// needs linear programs over the constraint. support_function is the one of the zonotope of the
// set, an upper bound.
//
// Syntax:
//           I = cPZ.interval();
//           s = cPZ.support_function(d);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           d - directions (..., n)
//
// Outputs:
//           I - an interval of dimension n that contains the set
//           s - upper bounds of the support function in the directions d (...)
//
// Guarantee: outer
//
// See also: zonotope

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/interval.m
// CORA: contSet/@conPolyZono/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval ConPolyZono::interval_impl() const {
    // 1. the reach of each block of generators
    const Tensor r_dep = generators().abs().sum(0), r_indep = independent_generators().abs().sum(0);
    // 2. the interval enclosure of the center
    return {c() - r_dep - r_indep, c() + r_dep + r_indep};
}

Tensor ConPolyZono::support_function_impl(const Tensor &d) const {
    // 1. the support function of the zonotope
    return zonotope("drop").support_function(d);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

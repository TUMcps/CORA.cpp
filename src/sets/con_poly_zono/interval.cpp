// interval - an interval that holds a constrained polynomial zonotope
//
// Without a method the constraint is ignored and the interval is
//
//           c -+ sum |G| -+ sum |GI|
//
// with the sums over the generators of both blocks; support_function(d) is the one of the zonotope
// of the set, an upper bound. The methods use the constraint and are tighter, for the price of
// linear programs.
//
// Syntax:
//           I = cPZ.interval();
//           I = cPZ.interval(method);
//           s = cPZ.support_function(d);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           method - how the constraint is used:
//             "conZonotope"   the interval of the constrained zonotope around the set
//             "interval"      the interval of the zonotope on the factor domain that the constraint
//                             leaves
//             "split"         the hull over the pieces after 8 halvings, one coordinate at a time
//           d - directions (..., n)
//
// Outputs:
//           I - an interval of dimension n that contains the set; empty if a method proves that the
//             set is empty
//           s - upper bounds of the support function in the directions d (...)
//
// Guarantee: outer
//
// See also: zonotope, con_zonotope, split_longest_gen

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       25-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/interval.m
// CORA: contSet/@conPolyZono/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The product of the ranges of the coordinates by halving; empty if one is.
Interval aux_split_box(const ConPolyZono &S) {
    const Tensor I = S.c().eye_like(S.dim());
    Interval box = priv_direction_range(S, I.slice(0, 0, 1), "split", 8);
    for (int64_t i = 1; i < S.dim() && !box.is_empty(); ++i) {
        const Interval side = priv_direction_range(S, I.slice(0, i, i + 1), "split", 8);
        box = side.is_empty() ? side : box.cart_prod(side);
    }
    return box.is_empty() ? Interval::empty(S.dim()) : box;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the method of ConPolyZono::interval is unknown or not supported.
void aux_check_inputs(const std::string &method) { priv_check_range_method(method); }

} // namespace


// ===========================================  MAIN  =========================================== //

Interval ConPolyZono::interval_impl() const {
    // 1. the reach of each block of generators
    const Tensor r_dep = generators().abs().sum(0), r_indep = independent_generators().abs().sum(0);
    // 2. the interval enclosure of the center
    return {c() - r_dep - r_indep, c() + r_dep + r_indep};
}

Interval ConPolyZono::interval(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
    }

    // 1. the pieces of every coordinate
    if (method == "split") {
        return aux_split_box(*this);
    }
    // 2. the zonotope on the domain that the constraints leave
    const std::optional<Zonotope> Z = priv_contracted_zonotope(*this, "linearize");
    // 3. none: the set is empty
    if (!Z) {
        return Interval::empty(dim());
    }
    // 4. its interval, or the one of the constrained zonotope
    return method == "interval" ? Z->interval() : con_zonotope().interval();
}

Tensor ConPolyZono::support_function_impl(const Tensor &d) const {
    // 1. the support function of the zonotope
    return zonotope("drop").support_function(d);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

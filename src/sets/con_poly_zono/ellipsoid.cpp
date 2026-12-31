// ellipsoid - an ellipsoid that encloses a constrained polynomial zonotope
//
// B are the principal axes of all generators (the eigenvectors of Gall' Gall, Gall = [G; GI])
// and I the interval enclosure of B' cPZ, which uses the constraints. The ellipsoid has the
// center q = B center(I) and the shape Q0 = B diag(rad(I)^2) B' scaled by an upper bound r of
// (x - q)' Q0^+ (x - q) over the set, with the pseudo-inverse Q0^+ (0 on flat axes). The bound r
// is taken over the polynomial zonotope of the quadratic map, without the constraints, by the
// method (PolyZonotope::ellipsoid), so the ellipsoid contains the set.
//
// Syntax:
//           E = cPZ.ellipsoid();
//           E = cPZ.ellipsoid(method);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           method - the upper bound of the quadratic form (optional):
//             "split" (default)   branch and bound by halving the longest generator
//             "interval"          the interval enclosure
//             "bnb"               Taylor-model branch and bound
//             "bnbAdv"            the same with the advanced splitting
//             "bernstein"         the Bernstein enclosure of the Taylor model
//
// Outputs:
//           E - an ellipsoid that contains cPZ
//
// Guarantee: outer
//
// See also: PolyZonotope::ellipsoid, interval, quad_map

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/methods.h"
#include "sets/poly_zonotope/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the method of ConPolyZono::ellipsoid is unknown.
void aux_check_inputs(const std::string &method) { priv_check_bound_method(method); }

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid ConPolyZono::ellipsoid(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
    }

    // 1. the principal axes of all generators
    const Tensor B =
        priv_principal_axes(Tensor::concat({generators(), independent_generators()}, -2));
    // 2. the center, the shape and its pseudo-inverse from the interval enclosure in the axes
    const EllipsoidFrame F = priv_ellipsoid_frame(B, linear_map(B.matrix_transpose()).interval());
    // 3. an upper bound of the quadratic form, without the constraints
    const PolyZonotope S = poly_part().plus(-F.q).quad_map({F.Q0_pinv});
    const double r =
        methods::poly_zonotope_support_function().call(method, S, c().ones_like({1}), 8);
    // 4. the ellipsoid of the scaled shape around the center
    return {F.q, F.Q0 * r};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

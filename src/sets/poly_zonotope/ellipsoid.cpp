// ellipsoid - an ellipsoid that encloses a polynomial zonotope
//
// The orthonormal basis B of the principal axes of the generators (the eigenvectors of
// [G; GI]' [G; GI], which are the left singular vectors of [-G, G] of CORA) and the interval
// enclosure I of B' pZ give the shape Q0 = B diag(rad(I)^2) B' and the center q = B center(I).
// With the quadratic form x' Q0^+ x of the shifted set pZ - q (quad_map; a flat axis, rad 0,
// counts as 0 in the pseudo-inverse), r is an upper bound of its maximum by the method, and the
// ellipsoid {x | (x - q)' Q0^+ (x - q) <= r} of the shape r Q0 contains the set.
//
// Syntax:
//           E = pZ.ellipsoid();
//           E = pZ.ellipsoid(method);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           method - how the maximum of the quadratic form is bounded (optional):
//             "bernstein" (default)   the Bernstein polynomial of its Taylor model
//             "bnb"                   branch and bound of the Taylor model
//             "bnbAdv"                advanced branch and bound of the Taylor model
//             "interval"              the interval enclosure
//             "split"                 the interval enclosures of 8 halvings
//
// Outputs:
//           E - an ellipsoid that contains pZ
//
// Guarantee: outer
//
// See also: zonotope, quad_map, Ellipsoid

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/methods.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/poly_zonotope/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the method of PolyZonotope::ellipsoid is unknown.
void aux_check_inputs(const std::string &method) { priv_check_bound_method(method); }

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid PolyZonotope::ellipsoid(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
        priv_check_range({c_, G_, GI_});
    }

    // 1. the principal axes of all generators
    const Tensor B = priv_principal_axes(Tensor::concat({G_, GI_}, -2));
    // 2. the center, the shape and its pseudo-inverse from the interval enclosure in the axes
    const EllipsoidFrame F =
        priv_ellipsoid_frame(B, priv_vectors(*this).linear_map(B.matrix_transpose()).interval());
    // 3. an upper bound of the quadratic form of the shifted set
    const PolyZonotope S = plus(-F.q).quad_map({F.Q0_pinv});
    const double r =
        methods::poly_zonotope_support_function().call(method, S, c_.ones_like({1}), 8);
    // 4. the ellipsoid of the scaled shape around the center
    return {F.q, F.Q0 * r};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

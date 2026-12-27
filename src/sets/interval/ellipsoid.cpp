// ellipsoid - an ellipsoid that contains an interval or lies in it
//
// The center is that of the interval, and the shape matrix of the radii r, k of them not 0, is
//
//           Q = k diag(r^2)   (outer),   Q = diag(r^2)   (inner)
//
// the ellipsoid of least volume, which goes through the corners, and the one of greatest volume
// inside, both flat along the flat edges. For the outer one radii below 5e-3 are widened to it,
// unless they are 0.
//
// Syntax:
//           E = I.ellipsoid();
//           E = I.ellipsoid(method);
//
// Inputs:
//           I - an interval of dimension n, not empty, bounded (Error::wrong_value)
//           method - which ellipsoid is returned (optional):
//             "outer" (default)   an ellipsoid that contains the interval
//             "inner"             an ellipsoid inside the interval
//
// Outputs:
//           E - the ellipsoid with the center of I and the shape matrix Q (n, n)
//
// See also: zonotope, Ellipsoid::Ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       07-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Tobias Ladner
// CORA: contSet/@interval/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::ellipsoid are wrong.
void aux_check_inputs(const Interval &I, const std::string &method) {
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'outer' or 'inner', got '" + method + "'");
    }
    if (!(!I.is_empty())) {
        CORA_FAIL(Error::empty_set, std::string("the interval is empty"));
    }
    if (!I.is_bounded().all()) {
        CORA_FAIL(Error::wrong_value, std::string("an interval with an infinite bound has no "
                                                  "center, so no ellipsoid"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Interval::ellipsoid(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method);
    }

    // 1. the radii
    const Tensor rad = half_width();
    // 2. inner: they are the semi-axes
    if (method == "inner") {
        return Ellipsoid(center(), rad.expand_dims(-1).square().diag());
    }
    // 3. outer: radii below the minimum are widened to it, unless they are 0
    const Tensor positive = rad.greater(rad.zeros_like());
    const Tensor widened = Tensor::where(
        rad.less(rad.full_like(rad.shape(), numerics::kBoxRadiusMin)),
        Tensor::where(positive, rad.full_like(rad.shape(), numerics::kBoxRadiusMin), rad), rad);
    // 4. the number of edges that are not flat: the dimension of the box
    const double edges = positive.sum().item();
    // 5. the ellipsoid through the corners
    return Ellipsoid(center(), widened.expand_dims(-1).square().diag() * edges);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

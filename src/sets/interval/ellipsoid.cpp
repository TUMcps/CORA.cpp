// ellipsoid - an ellipsoid that contains an interval or lies in it
//
// The center is that of the interval, and the shape matrix of the radii r, k of them not 0, is
//
//           Q = diag((s r)^2),  s^2 = k   (outer),   Q = diag(r^2)   (inner)
//
// the ellipsoid of least volume, through the corners, with s rounded up until s^2 >= k, and the one
// of greatest volume inside, both flat along the flat edges. For the outer one radii below 5e-3 are
// widened to it, unless they are 0.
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
// CORALean: ContSet/Conversion/Float/Operations/Interval_to_Ellipsoid.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"

#include <cmath>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square root of n, the next double where its square is below n.
double aux_scaling(double n) {
    const double s = std::sqrt(n);
    return s * s < n ? std::nextafter(s, 2 * s) : s;
}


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

    // 1. inner: the radii are the semi-axes
    if (method == "inner") {
        return Ellipsoid(center(), half_width().expand_dims(-1).square().diag());
    }
    // 2. outer: radii that reach both ends; those below the minimum are widened to it, unless they
    // are 0
    const Tensor c = center(), rad = (sup_ - c).maximum(c - inf_);
    const Tensor positive = rad.greater(rad.zeros_like());
    const Tensor widened = Tensor::where(
        rad.less(rad.full_like(rad.shape(), numerics::kBoxRadiusMin)),
        Tensor::where(positive, rad.full_like(rad.shape(), numerics::kBoxRadiusMin), rad), rad);
    // 3. the scaling that takes the corners in, for the edges that are not flat
    const double s = aux_scaling(positive.sum().item());
    // 4. the ellipsoid through the corners
    return Ellipsoid(c, (widened * s).square().expand_dims(-1).diag());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

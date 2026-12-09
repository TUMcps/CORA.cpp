// ellipsoid - an ellipsoid that contains an interval
//
// The center is the center of the interval, and the shape matrix of the radii r is
//
//           Q = n diag(r^2)
//
// the ellipsoid through the corners of the interval. Radii below 5e-3 are widened to it, unless
// they are 0: an interval that is a point gives Q = 0.
//
// Syntax:
//           E = I.ellipsoid();
//           E = I.ellipsoid(method);
//
// Inputs:
//           I - an interval of dimension n, not empty, bounded (Error::wrong_value); no radius is
//             zero unless all of them are
//           method - which enclosure is returned (optional):
//             "outer" (default)   an ellipsoid that contains the interval
//             "inner"             Error::not_supported (a semidefinite program)
//
// Outputs:
//           E - the ellipsoid with the center of I and the shape matrix Q (n, n)
//
// See also: zonotope, Ellipsoid::Ellipsoid

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann, Tobias Ladner
// CORA: contSet/@interval/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::ellipsoid are wrong.
void aux_check_inputs(const Interval &I, const std::string &method) {
    // only the method "outer" is available, and only for a nonempty interval
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "Ellipsoid: the method must be 'outer' or 'inner', got '" + method + "'");
    }
    if (!(method == "outer")) {
        CORA_FAIL(Error::not_supported,
                  std::string("Ellipsoid: the method 'inner' needs an SDP solver"));
    }
    if (!(!I.is_empty())) {
        CORA_FAIL(Error::empty_set, std::string("Ellipsoid: the interval is empty"));
    }
    if (!I.is_bounded().all()) {
        CORA_FAIL(Error::wrong_value,
                  std::string("Ellipsoid: an interval with an infinite bound has no "
                              "center, so no ellipsoid"));
    }
    // a flat edge leaves fewer than n generators: the interval needs the minimum volume ellipsoid
    const Tensor rad = I.half_width();
    if (!(rad.min().item() > 0.0 || rad.max().item() == 0.0)) {
        CORA_FAIL(Error::not_supported, std::string("Ellipsoid: an interval with a flat edge needs "
                                                    "the minimum volume enclosing ellipsoid"));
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

    // 1. radii below the minimum are widened to it, unless they are 0
    const Tensor rad = half_width();
    // 2. the radii that count
    const Tensor positive = rad.greater(rad.zeros_like());
    // 3. widened
    const Tensor widened = Tensor::where(
        rad.less(rad.full_like(rad.shape(), numerics::kBoxRadiusMin)),
        Tensor::where(positive, rad.full_like(rad.shape(), numerics::kBoxRadiusMin), rad), rad);

    // 4. dimension
    const double n = static_cast<double>(dim());
    // 5. the ellipsoid
    return Ellipsoid(center(), widened.expand_dims(-1).square().diag() * n);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

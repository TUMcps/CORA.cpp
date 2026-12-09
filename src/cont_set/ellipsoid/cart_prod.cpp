// cart_prod - the Cartesian product of an ellipsoid with an ellipsoid or a point
//
// With a point the product is exact: the centers stack and Q is padded with zeros. With an
// ellipsoid the result is the ellipsoid of the product of the two interval enclosures: each
// interval is widened to radius at least 5e-3 in its small coordinates, then Q = k diag(r^2) around
// the center of the interval, r the radii and k the number of nonzero radii. Both operands have one
// batch shape and are not empty.
//
// Syntax:
//           R = E.cart_prod(S);
//           R = E.cart_prod(S, method);
//           R = E.cart_prod(p, method);
//           R = Ellipsoid::cart_prod(p, E);
//           R = Ellipsoid::cart_prod(p, E, method);
//
// Inputs:
//           E - ellipsoid of dimension n1
//           S - ellipsoid of dimension n2
//           p - point (batch..., n2); as the first operand (batch..., n1)
//           method - which product is returned (optional):
//             "outer" (default)   an ellipsoid that contains the product
//             "inner", "exact"    Error::not_supported
//
// Outputs:
//           R - the ellipsoid of dimension n1 + n2, in the order of the operands
//
// See also: Interval::cart_prod, Zonotope::cart_prod

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// The refusal of method: only "outer" is computed.
void aux_check_mode(const std::string &method) {
    if (method == "outer") {
        return;
    }
    if (method == "inner" || method == "exact") {
        CORA_FAIL(Error::not_supported,
                  "cart_prod supports only method = 'outer' for ellipsoids, got '" + method + "'");
    }
    CORA_FAIL(Error::wrong_value, "cart_prod: the method must be 'exact', 'outer' or 'inner'");
}

/// The refusal of operands of different batch shapes or an empty one, if any.
void aux_check_operand(const Ellipsoid &E1, const Ellipsoid &E2) {
    if (priv_is_empty(E1) || priv_is_empty(E2)) {
        CORA_FAIL(Error::empty_set, std::string("cart_prod: an ellipsoid is empty"));
    }
    const auto batch = [](const Ellipsoid &E) {
        return std::vector<int64_t>(E.Q().shape().begin(), E.Q().shape().end() - 2);
    };
    if (batch(E1) != batch(E2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "cart_prod: the ellipsoids must have the same batch shape, got " +
                      shape_text(E1.Q().shape()) + " and " + shape_text(E2.Q().shape()));
    }
}

/// Raises if the point is refused.
void aux_check_point(const Tensor &p) {
    if (p.defined() && p.ndim() >= 1) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch,
              "cart_prod: the point must be a vector (..., n), got the shape " +
                  (p.defined() ? shape_text(p.shape()) : std::string("()")));
}


// Products ----------------------------------------------------------------------------------------

/// The point p as an ellipsoid with Q = 0.
Ellipsoid aux_point(const Tensor &p) {
    const int64_t n = p.size(-1);
    return {p, zeros_block(p.expand_dims(-1), n, n)};
}

/// The product of two ellipsoids by one point: centers stack, Q on the block diagonal.
Ellipsoid aux_with_point(const Ellipsoid &E, const Ellipsoid &point, bool point_first) {
    const Ellipsoid &a = point_first ? point : E, &b = point_first ? E : point;
    return {Tensor::concat({a.q(), b.q()}, -1), Tensor::block_diag({a.Q(), b.Q()})};
}

/// The ellipsoid of an interval: the radii below the
/// minimum are widened to it, then Q = k diag(r^2) with k the number of nonzero radii.
Ellipsoid aux_of_box(const Interval &box) {
    const Tensor rad = box.half_width();
    const Tensor small = rad.less(rad.full_like(rad.shape(), numerics::kBoxRadiusMin));
    // a radius of zero stays zero (the factor would be infinite)
    const Tensor positive = rad.greater(rad.zeros_like());
    const Tensor factor = Tensor::where(
        small.multiply(positive),
        numerics::kBoxRadiusMin / Tensor::where(positive, rad, rad.ones_like()), rad.ones_like());
    const Interval widened = box.enlarge(factor);
    const Tensor r = widened.half_width().expand_dims(-1);
    const Tensor k = r.greater(r.zeros_like()).sum(-2, true);
    return {widened.center(), r.square().diag().multiply(k)};
}

/// The interval of an ellipsoid and the interval enclosure of another side by side.
Interval aux_boxes(const Ellipsoid &E1, const Ellipsoid &E2) {
    const Interval I1 = E1.interval(), I2 = E2.interval();
    return {Tensor::concat({I1.inf(), I2.inf()}, -1), Tensor::concat({I1.sup(), I2.sup()}, -1)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::cart_prod are wrong.
void aux_check_inputs(const Ellipsoid &self, const std::string &method, const Ellipsoid &S) {
    // the method and the operands are checked before the intervals are formed
    aux_check_mode(method);
    aux_check_operand(self, S);
}

/// Raises if the inputs of Ellipsoid::cart_prod are wrong.
void aux_check_inputs(const Ellipsoid &self, const std::string &method, const Tensor &p) {
    aux_check_mode(method);
    aux_check_point(p);
    aux_check_operand(self, aux_point(p));
}

/// Raises if the inputs of Ellipsoid::cart_prod are wrong.
void aux_check_inputs(const std::string &method, const Tensor &p, const Ellipsoid &E) {
    aux_check_mode(method);
    aux_check_point(p);
    aux_check_operand(aux_point(p), E);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Entries -----------------------------------------------------------------------------------------

Ellipsoid Ellipsoid::cart_prod(const Ellipsoid &S, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, S);
    }

    // 1. the product
    return aux_of_box(aux_boxes(*this, S));
}

Ellipsoid Ellipsoid::cart_prod(const Tensor &p, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, p);
    }

    // 1. a point is an ellipsoid without extent
    const Ellipsoid point = aux_point(p);
    // 2. the product with a point
    return aux_with_point(*this, point, false);
}

Ellipsoid Ellipsoid::cart_prod(const Tensor &p, const Ellipsoid &E, const std::string &method) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, p, E);
    }

    // 1. the point comes first in the product
    const Ellipsoid point = aux_point(p);

    // 2. the product with the point first
    return aux_with_point(E, point, true);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

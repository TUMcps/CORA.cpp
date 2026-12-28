// ellipsoid - an ellipsoid that is the capsule, contains it or lies in it
//
// A capsule without a generator is a ball, the ellipsoid with the shape matrix r^2 I around c; the
// empty capsule gives the empty ellipsoid. A capsule with a generator g is no ellipsoid: "outer" is
// the ellipsoid of least volume around the balls at its ends (Ellipsoid::unite), which contains
// their hull, the capsule; "inner" has the semi-axis |g| + r along g and r in every other
// direction. A batch is refused.
//
// Syntax:
//           E = C.ellipsoid();
//           E = C.ellipsoid(method);
//
// Inputs:
//           C - a capsule of dimension n, not a batch
//           method - which ellipsoid is returned for a capsule with a generator (optional):
//             "exact" (default)   Error::no_exact_alg, a capsule is no ellipsoid
//             "outer"             an ellipsoid that contains the capsule
//             "inner"             an ellipsoid inside the capsule
//             a ball gives the same ellipsoid for every value
//
// Outputs:
//           E - the ellipsoid; {x | (x - c)' (r^2 I)^+ (x - c) <= 1} for a ball
//
// See also: zonotope, polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@capsule/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "sets/capsule/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the capsule has no generator: then it is a ball.
bool aux_is_ball(const Capsule &C) {
    return priv_all(C.generator().equal(C.generator().zeros_like()).expand_dims(-1));
}

/// The inner ellipsoid: Q = r^2 I + ((|g| + r)^2 - r^2) g g' / |g|^2.
Ellipsoid aux_inner(const Tensor &c, const Tensor &g, const Tensor &r) {
    const Tensor length = g.square().sum().sqrt(), axis = (g / length.item()).expand_dims(-1);
    const Tensor stretch = (length + r).square() - r.square();
    return {c, c.eye_like(c.shape()[0]).multiply(r.square()) +
                   axis.matmul(axis.matrix_transpose()).multiply(stretch)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::ellipsoid are wrong.
void aux_check_inputs(const std::string &method, const Capsule &self, const Tensor &cc) {
    if (!(method == "exact" || method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'exact', 'outer' or 'inner', got '" + method + "'");
    }
    if (!(cc.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single capsule, not a batch"));
    }
    if (method == "exact" && !self.is_empty() && !aux_is_ball(self)) {
        CORA_FAIL(
            Error::no_exact_alg,
            std::string("a capsule with a generator is no ellipsoid, use 'outer' or 'inner'"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Capsule::ellipsoid(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, *this, cc());
    }

    // 1. the empty capsule is the empty ellipsoid
    if (is_empty()) {
        return Ellipsoid::empty(dim());
    }
    // 2. the ball
    const Tensor ball = rc().square().multiply(c_.eye_like(dim()));
    // 3. a capsule without length is one
    if (aux_is_ball(*this)) {
        return {c_, ball};
    }
    // 4. inner: stretched along the generator; outer: around the balls at both ends
    return method == "inner" ? aux_inner(c_, g_, r_)
                             : Ellipsoid(c_ + g_, ball).unite(Ellipsoid(c_ - g_, ball));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

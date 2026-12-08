// ellipsoid - an ellipsoid that is the capsule, or contains it
//
// A capsule without a generator is a ball, the ellipsoid with the shape matrix r^2 I around c; the
// empty capsule gives the empty ellipsoid. A capsule with a generator is no ellipsoid and the
// others need a union of two ellipsoids, which is not supported. A batch is refused.
//
// Syntax:
//           E = C.ellipsoid();
//           E = C.ellipsoid(method);
//
// Inputs:
//           C - a capsule of dimension n, not a batch
//           method - which ellipsoid is returned for a capsule with a generator (optional):
//             "exact" (default)   Error::no_exact_alg, a capsule is no ellipsoid
//             "outer"             Error::not_supported (an enclosing union of two ellipsoids)
//             "inner"             Error::not_supported (an inscribed union of two ellipsoids)
//             a ball gives the same ellipsoid for every value
//
// Outputs:
//           E - the ellipsoid {x | (x - c)' (r^2 I)^+ (x - c) <= 1} of a ball
//
// See also: zonotope, polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@capsule/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cont_set/capsule/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::ellipsoid are wrong.
void aux_check_inputs(const std::string &method, const Capsule &self, const Tensor &cc) {
    if (!(method == "exact" || method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "ellipsoid: the method must be 'exact', 'outer' or 'inner', got '" + method +
                      "'");
    }
    if (!(cc.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("ellipsoid: it supports a single capsule, not a batch"));
    }
    if (self.is_empty()) {
        return;
    }
    // a capsule without generator is a ball, an ellipsoid whatever the method
    const bool ball = priv_all(
        self.generator().expand_dims(-1).equal(self.generator().expand_dims(-1).zeros_like()));
    if (!ball) {
        if (!(method != "exact")) {
            CORA_FAIL(
                Error::no_exact_alg,
                std::string("ellipsoid: a capsule with a generator is no ellipsoid, use 'outer'"));
        }
        CORA_FAIL(Error::not_supported, "ellipsoid: the method '" + method +
                                            "' needs the union of two ellipsoids (an SDP)");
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
    // 2. a ball around the center
    return {c_, rc().square().multiply(c_.eye_like(dim()))};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

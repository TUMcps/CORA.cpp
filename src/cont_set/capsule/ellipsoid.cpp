// ellipsoid - an ellipsoid of a capsule, as CORA's capsule.ellipsoid
//
// A capsule without a generator is the ball of the ellipsoid r^2 I around c; the empty capsule
// gives the empty ellipsoid. With a generator the capsule is no ellipsoid: "exact" is
// Error::no_exact_alg, and "outer" and "inner" need the SDP-based union of ellipsoids and are
// Error::not_supported.
//
// Syntax:
//           E = C.ellipsoid();
//           E = C.ellipsoid(method);
//
// Inputs:
//           method - "exact" (default), "outer" or "inner"
//
// Outputs:
//           E - the ellipsoid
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
#include "cora/global/within_tol.h"
#include "global/format.h"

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
    // CORA ignores the method for a capsule without generator, which is a ball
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

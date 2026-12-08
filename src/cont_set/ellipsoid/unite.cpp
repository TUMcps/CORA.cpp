// unite - an ellipsoid that contains the union of two ellipsoids
//
// Method "inner" returns the ellipsoid itself. Method "outer": an empty operand gives the other,
// and a point inside the other ellipsoid is absorbed. The smallest enclosing ellipsoid of two
// proper ellipsoids needs a semidefinite program, which is not available: Error::not_supported.
//
// Syntax:
//           Eres = E.unite(S);
//           Eres = E.unite(S, method);
//           Eres = E.unite(p);
//           Eres = E.unite(p, method);
//
// Inputs:
//           E - ellipsoid of dimension n
//           S - ellipsoid of dimension n
//           p - point (n)
//           method - which enclosure is returned:
//             "outer" (default)   an ellipsoid that contains the union
//             "inner"             the ellipsoid E itself
//
// Outputs:
//           Eres - the ellipsoid
//
// See also: convex_hull, contains
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex Optimization", Cambridge University Press, 2004.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::unite are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &p) {
    if (!(p.defined() && p.ndim() == 1 && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "unite: the point must be a vector (" +
                                                 std::to_string(self.dim()) + "), got the shape " +
                                                 (p.defined() ? shape_text(p.shape()) : "()"));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::unite are wrong.
void aux_check_inputs(const Ellipsoid &self, const std::string &method, const Ellipsoid &S) {
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "unite: the method must be 'outer' or 'inner', got '" + method + "'");
    }
    if (!(self.Q().ndim() == 2 && S.Q().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("unite: it supports single ellipsoids, not a batch"));
    }
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "unite: the ellipsoids differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::unite(const Ellipsoid &S, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, S);
    }

    // 1. an empty operand
    if (priv_is_empty(S)) {
        return *this;
    }
    // 2. inner or empty
    if (method == "inner" || priv_is_empty(*this)) {
        return method == "inner" ? *this : S;
    }

    // 3. a point inside the other ellipsoid adds nothing
    if (priv_is_point(S) && contains(S.q_).all()) {
        return *this;
    }
    // 4. a point inside
    if (priv_is_point(*this) && S.contains(q_).all()) {
        return S;
    }
    // 5. not supported
    CORA_FAIL(Error::not_supported,
              "unite: the smallest ellipsoid around two ellipsoids needs an SDP solver");
}

Ellipsoid Ellipsoid::unite(const Tensor &p, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, p);
    }

    // 1. the union with the point
    return unite(Ellipsoid(p, Q_.zeros_like({dim(), dim()}), tol_), method);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

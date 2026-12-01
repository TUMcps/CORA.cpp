// unite - an ellipsoid that holds the union of two, as CORA's ellipsoid.or
//
// Mode "inner" returns the ellipsoid itself, as CORA. "outer": an empty operand gives the other,
// and a point inside the other ellipsoid is absorbed. The smallest enclosing ellipsoid of two
// proper ones is an SDP, which CORA.cpp lacks: Error::not_supported.
//
// Syntax:
//           Eres = E.unite(S);   Eres = E.unite(S, method);   Eres = E.unite(p, method);
//
// Inputs:
//           S - ellipsoid
//           p - a point (n)
//           method - "outer" (default) or "inner"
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
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "global/format.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::unite(const Ellipsoid &S, const std::string &method) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(method == "outer" || method == "inner", Error::wrong_value, [&] {
        return "unite: the method must be 'outer' or 'inner', got '" + method + "'";
    });
    CORA_CHECK(S.dim() == dim(), Error::dimension_mismatch, [&] {
        return "unite: the ellipsoids differ in dimension, " + std::to_string(dim()) + " and " +
               std::to_string(S.dim());
    });
    if (priv_is_empty(S)) return *this;
    if (method == "inner" || priv_is_empty(*this)) return method == "inner" ? *this : S;
    CORA_CHECK(Q_.ndim() == 2 && S.Q_.ndim() == 2, Error::not_supported,
               [] { return std::string("unite: it supports single ellipsoids, not a batch"); });
    // end of input checks ---

    // a point inside the other ellipsoid adds nothing
    if (priv_is_point(S) && contains(S.q_).all()) return *this;
    if (priv_is_point(*this) && S.contains(q_).all()) return S;
    CORA_FAIL(Error::not_supported,
              "unite: the smallest ellipsoid around two ellipsoids needs an SDP solver");
}

Ellipsoid Ellipsoid::unite(const Tensor &p, const std::string &method) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(p.defined() && p.ndim() == 1 && is_vector(p, dim()), Error::dimension_mismatch, [&] {
        return "unite: the point must be a vector (" + std::to_string(dim()) + "), got the shape " +
               (p.defined() ? shape_text(p.shape()) : "()");
    });
    // end of input checks ---

    return unite(Ellipsoid(p, Q_.zeros_like({dim(), dim()}), tol_), method);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //

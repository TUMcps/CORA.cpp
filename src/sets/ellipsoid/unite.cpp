// unite - an ellipsoid that contains the union of ellipsoids, points and polytopes
//
// Method "inner" returns the ellipsoid itself. Method "outer" is the ellipsoid of least volume
// around all sets [1], a semidefinite program whose result is scaled until it holds them; a
// polytope enters as the ellipsoid around it (Polytope::ellipsoid, "outer"). Empty sets add
// nothing, and a point inside the ellipsoid leaves it unchanged. The result is flat where the
// union is.
//
// Syntax:
//           Eres = E.unite(S);
//           Eres = E.unite(S, method);
//           Eres = E.unite(p, method);
//           Eres = E.unite(P, method);
//           Eres = E.unite(list, method);
//
// Inputs:
//           E - ellipsoid of dimension n
//           S - ellipsoid of dimension n
//           p - point (n)
//           P - bounded polytope of dimension n
//           list - ellipsoids of dimension n, enclosed together
//           method - which enclosure is returned (optional):
//             "outer" (default)   an ellipsoid that contains the union
//             "inner"             the ellipsoid E itself
//
// Outputs:
//           Eres - the ellipsoid
//
// Guarantee: outer
//
// See also: convex_hull, contains
//
// References:
//    [1] S. Boyd, L. Vandenberghe. "Convex Optimization", Cambridge University Press, 2004.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether S is a point in the nonempty E.
bool aux_adds_nothing(const Ellipsoid &E, const Ellipsoid &S) {
    return !priv_is_empty(E) && !priv_is_empty(S) && priv_is_point(S) && E.contains(S.q()).all();
}

/// The sets of the union that count: E and the list without empty sets and points inside E.
std::vector<Ellipsoid> aux_that_count(const Ellipsoid &E, const std::vector<Ellipsoid> &list) {
    std::vector<Ellipsoid> all;
    if (!priv_is_empty(E)) {
        all.push_back(E);
    }
    for (const Ellipsoid &S : list) {
        if (!priv_is_empty(S) && !aux_adds_nothing(E, S)) {
            all.push_back(S);
        }
    }
    return all;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::unite are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &p) {
    if (!(p.defined() && p.ndim() == 1 && is_vector(p, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the point must be a vector (" +
                                                 std::to_string(self.dim()) + "), got the shape " +
                                                 (p.defined() ? shape_text(p.shape()) : "()"));
    }
}

/// Raises if the method is unknown, a batch is given, or the other set has not the dimension n.
void aux_check_inputs(const Ellipsoid &self, const std::string &method, int64_t n) {
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'outer' or 'inner', got '" + method + "'");
    }
    if (!(self.Q().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports single ellipsoids, not a batch"));
    }
    if (!(n == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the sets differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(n));
    }
}

/// Raises if the inputs of Ellipsoid::unite are wrong.
void aux_check_inputs(const Ellipsoid &self, const std::string &method, const Ellipsoid &S) {
    aux_check_inputs(self, method, S.dim());
    if (!(S.Q().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports single ellipsoids, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::unite(const std::vector<Ellipsoid> &list, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        for (const Ellipsoid &S : list) {
            aux_check_inputs(*this, method, S);
            priv_check_range({q_, Q_.abs().sqrt(), S.q(), S.Q().abs().sqrt()});
        }
    }

    // 1. the ellipsoid itself is inside the union
    if (method == "inner") {
        return *this;
    }
    // 2. empty sets and points inside this ellipsoid add nothing
    const std::vector<Ellipsoid> all = aux_that_count(*this, list);
    // 3. the ellipsoid of least volume around the others
    if (all.size() < 2) {
        return all.empty() ? *this : all.front();
    }
    // 4. checked: it is proved to hold them
    return priv_proved_around(priv_or_ellipsoid_oa(all), [&](const Ellipsoid &E) {
        return std::ranges::all_of(all,
                                   [&](const Ellipsoid &S) { return E.contains(S, "exact", 0.0); });
    });
}

Ellipsoid Ellipsoid::unite(const Ellipsoid &S, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, S);
    }

    // 1. a point inside the other ellipsoid adds nothing to it
    if (method == "outer" && aux_adds_nothing(S, *this)) {
        return S;
    }
    // 2. the union of a list of one
    return unite(std::vector<Ellipsoid>{S}, method);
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

Ellipsoid Ellipsoid::unite(const Polytope &P, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method, P.dim());
    }

    // 1. the union with the ellipsoid around the polytope
    return method == "inner" ? *this : unite(P.ellipsoid("outer"), method);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

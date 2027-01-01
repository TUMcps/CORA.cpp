// contains - whether a polynomial zonotope holds points or sets
//
// Containment in a polynomial zonotope is hard in general: with method "approx" a true answer is
// proven (an interval Newton test on the factor domain) and a false one is certain only when
// contracting the factor domains disproves a set; otherwise false means unknown, which
// contains_certified tells. Method "exact" decides a set that is one point or a zonotope, and
// refuses the others. While linprog checks its answers (the lean backend), and at tol 0, points
// are held only with factors that exact arithmetic proves.
//
// Syntax:
//           Mask res = pZ.contains(points);
//           Mask res = pZ.contains(points, method, tol);
//           auto [res, certain] = pZ.contains_certified(S);
//           auto [res, certain] = pZ.contains_certified(S, method, tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           points - points (..., N, n) or (n)
//           S - a set of dimension n: zonotope, interval, polytope, constrained zonotope, zonotope
//             bundle, polynomial or constrained polynomial zonotope
//           method - "exact" (default) or "approx"
//           tol - how far a point may lie from the value at zero, or outside a zonotope
//
// Outputs:
//           res - whether the point or set is proven inside
//           certain - whether res is proven
//
// See also: contains_point_set
//
// References: none (see private/priv_image.h)

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv_image.h"

#include "sets/poly_zonotope/private/priv.h"

#include <string>
#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Mask PolyZonotope::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. a zonotope is decided by its own test
    if (method == "exact" && representsa("zonotope") && !representsa("point")) {
        return priv_zonotope(*this).contains(p, "exact", tol);
    }
    // 2. else the proofs
    return priv_contains_points(priv_poly_map(*this), dim(), p, method, tol);
}

std::pair<bool, bool> PolyZonotope::contains_certified(const ContSet &S, const std::string &method,
                                                       Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        if (S.dim() != dim()) {
            CORA_FAIL(Error::dimension_mismatch, "the sets must have the same dimension");
        }
        if (method != "exact" && method != "approx") {
            CORA_FAIL(Error::wrong_value, "the method must be 'exact' or 'approx'");
        }
    }
    // 1. exact: a set that is a zonotope, for a zonotope or an interval inside it
    if (method == "exact" && !S.representsa("emptySet", tol)) {
        if (!representsa("zonotope") ||
            !(S.class_id() == ClassId::zonotope || S.class_id() == ClassId::interval)) {
            CORA_FAIL(Error::not_supported,
                      "no exact algorithm for these sets; use method 'approx'");
        }
        const Zonotope Z = priv_zonotope(*this);
        const bool res = S.class_id() == ClassId::zonotope
                             ? Z.contains(static_cast<const Zonotope &>(S), "exact", tol)
                             : Z.contains(static_cast<const Interval &>(S), "exact", tol);
        return {res, true};
    }
    // 2. else the disproof and the proof
    return priv_contains_set(priv_poly_map(*this), dim(), S, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //

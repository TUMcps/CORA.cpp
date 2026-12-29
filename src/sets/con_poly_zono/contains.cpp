// contains - whether a constrained polynomial zonotope holds points or sets
//
// The constraints A alpha^EC = b are further rows of the map of the set, with the target zero, and
// containment is that of the polynomial zonotope (priv_contains): true is proven, false is certain
// only when disproven, otherwise unknown. There is no exact method. While linprog checks its
// answers (the lean backend), and at tol 0, points are held only with factors that exact
// arithmetic proves.
//
// Syntax:
//           Mask res = cPZ.contains(points, "approx");
//           Mask res = cPZ.contains(points, "approx", tol);
//           auto [res, certain] = cPZ.contains_certified(S);
//           auto [res, certain] = cPZ.contains_certified(S, method, tol);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           points - points (..., N, n) or (n)
//           S - a set of dimension n, as for the polynomial zonotope
//           method - "approx" (default); "exact" raises Error::not_supported
//           tol - how far a point may lie from the value at zero
//
// Outputs:
//           res - whether the point or set is proven inside
//           certain - whether res is proven
//
// See also: cora/sets/poly_zonotope/poly_zonotope.h
//
// References: none (see private/priv_image.h)

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/mask.h"
#include "sets/poly_zonotope/private/priv_image.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The map of the set with its constraint rows.
PolyMap aux_map(const ConPolyZono &S) {
    PolyMap f = priv_poly_map(S.poly_part());
    priv_add_constraints(f, S.A(), S.b(), S.constraint_exponents());
    return f;
}

/// Raises unless S has n dimensions and the method is "approx".
void aux_check_inputs(int64_t n, const ContSet &S, const std::string &method) {
    if (S.dim() != n) {
        CORA_FAIL(Error::dimension_mismatch, "the sets must have the same dimension");
    }
    if (method != "approx") {
        CORA_FAIL(Error::not_supported, "a constrained polynomial zonotope has method 'approx'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Mask ConPolyZono::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. CORA has no exact method
    if (method == "exact") {
        CORA_FAIL(Error::not_supported,
                  "no exact algorithm for this set; method 'approx' proves containment only");
    }
    // 2. the proofs
    return priv_contains_points(aux_map(*this), dim(), p, method, tol);
}

std::pair<bool, bool> ConPolyZono::contains_certified(const ContSet &S, const std::string &method,
                                                      Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), S, method);
    }

    // 1. the disproof and the proof
    return priv_contains_set(aux_map(*this), dim(), S, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
